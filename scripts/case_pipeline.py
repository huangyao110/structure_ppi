"""Bound MSA, GPU and scoring concurrency independently for multi-case workflows."""

import heapq
import logging
import math
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from queue import Empty, Queue
from threading import Event

if __package__:
    from . import config
    from .bench_batch import BatchCache, case_alignments
    from .gpu_profile import shape
    from .gpu_schedule import load_history
    from .infer_cuda import profile_signature
    from .msa_cache import a3m_query, find_cached_alignments
    from .progress import InferenceProgress
    from .simplefold2_runner import BatchWorker
    from .utils import md5_str
    from .workflow import complex_identity, managed_path, register_inputs, result_directory, run_logged_stage
else:
    import config
    from bench_batch import BatchCache, case_alignments
    from gpu_profile import shape
    from gpu_schedule import load_history
    from infer_cuda import profile_signature
    from msa_cache import a3m_query, find_cached_alignments
    from progress import InferenceProgress
    from simplefold2_runner import BatchWorker
    from utils import md5_str
    from workflow import complex_identity, managed_path, register_inputs, result_directory, run_logged_stage


def balanced_batch(pending, lanes, limit, refs):
    """Pack one wave by estimated cost, taking only the first lane off the queue."""
    if lanes == 1 or limit == 1:
        batch = pending[:limit]
        del pending[:limit]
        return batch
    wave = pending[:lanes * limit]
    loads = [(0, i) for i in range(lanes)]
    batches = [[] for _ in loads]
    for path in wave:
        total, i = heapq.heappop(loads)
        batches[i].append(path)
        if len(batches[i]) < limit:
            heapq.heappush(loads, (total + sum(map(len, refs[path].sequences)) ** 2, i))
    selected = set(batches[0])
    pending[:len(wave)] = [p for p in wave if p not in selected]
    return batches[0]


def prepare_msa(root, refs, args, on_ready):
    sequences = list(dict.fromkeys(seq for ref in refs.values() for seq in ref.sequences))
    filename = "batch_sequences.fa" if (root / "pair_plan.json").exists() else config.BENCH_FASTA_FILENAME
    fasta = managed_path(root, filename)
    fasta.write_text("".join(f">{md5_str(seq)}\n{seq}\n" for seq in sequences), encoding="utf-8")
    options = ["-i", str(fasta), "--cpu", str(args.msa_cpu), "--timeout", str(args.msa_timeout)]
    if args.msa_server:
        options += ["--msa-server", args.msa_server]
    if getattr(args, "msa_offline", False):
        options.append("--msa-offline")
    if args.msa_dir:
        options += ["--msa-dir", str(args.msa_dir)]
    code, reason = run_logged_stage("msa", root, options, on_msa=on_ready)
    if code == 130:
        raise KeyboardInterrupt
    return reason


def prepare_cases(root, refs, rows, args, fail, prepare, transform, alignments, on_ready):
    """Publish each case once, after all required alignments and any trimming."""
    if prepare is None:
        on_ready(list(refs))
        return
    missing = {path: set(ref.sequences) for path, ref in refs.items()}
    waiting = defaultdict(list)
    for path, seqs in missing.items():
        for seq in seqs:
            waiting[seq].append(path)

    def accept(paths):
        ready = []
        for filename in paths:
            path = Path(filename)
            seq = (a3m_query(path) or "").upper()
            if seq not in waiting:
                continue
            alignments[seq] = path
            for ref_path in waiting.pop(seq):
                missing[ref_path].remove(seq)
                if not missing[ref_path]:
                    if transform is None or transform(ref_path, alignments):
                        ready.append(ref_path)
        if ready:
            on_ready(ready)

    reason = prepare(root, refs, args, accept)
    if waiting:
        # Recover any alignments published just before a worker exited.
        accept(find_cached_alignments(root / config.RESULT_DIRS["msa"], waiting).values())
    for path, seqs in missing.items():
        if seqs:
            ref = refs[path]
            chains = [chain for chain, seq in zip(ref.chains, ref.sequences) if seq in seqs]
            fail(rows[path], "msa", f"No MSA for chain(s) {', '.join(chains)}. {reason}")


def run_cases(root, refs, rows, jobs, args, score_case, fail, *, prepare, predict_cases, transform=None,
              label="Inference"):
    """Give each ready case to one GPU group and score it as soon as its lock is released."""
    alignments = {}
    groups = getattr(args, "device_groups", (None,))
    # With fewer cases than groups, distribute disjoint model/seed ranges within each case.
    split = len(jobs) > 1 and 0 < len(refs) < len(groups)
    lanes = groups[:len(refs)] if split else groups
    queue = Queue()
    results = {}
    cancelled = Event()
    history = load_history(args, groups) if getattr(args, "gpu_profile", None) else None
    shapes = {}
    ready_since = {}
    runners = {}
    plan = []
    if history:
        counts = Counter(job.model for job in jobs)
        plan = [profile_signature(model, args, runners, count) for model, count in counts.items()]

    def enqueue(ready):
        if ready:
            if history:
                for path in ready:
                    seqs = refs[path].sequences
                    a3ms = case_alignments(refs[path], alignments, args)
                    shapes[path] = shape(seqs, a3ms, plan)
                    ready_since[path] = time.monotonic()
            queue.put(("ready", ready))

    def submit_score(path):
        if not cancelled.is_set() and any(row["status"] == "predicted" for row in rows[path]):
            queued = time.monotonic()

            def score():
                if history:
                    logging.info("%s: score queue wait %.3fs", path.name, time.monotonic() - queued)
                return score_case(path, cancelled)

            results[path] = scoring.submit(score)

    caches = {group: BatchCache(runners=runners) for group in groups}

    def split_case(path, devices):
        ref = refs[path]
        pool = groups[groups.index(devices)::len(lanes)]
        case = managed_path(root, getattr(ref, "case_dir", Path(config.BENCH_CASES_DIR) / path.name))
        count = min(len(jobs), len(pool))

        def part(i):
            group = pool[i]
            span = slice(i * len(jobs) // count, (i + 1) * len(jobs) // count)
            subset = jobs[span]
            entries = rows[path][span]

            def run():
                predict_cases(root, {path: ref}, {path: entries}, subset, alignments, args, cache=caches[group],
                              cancelled=cancelled, devices=group, locked_case=case, progress=progress)

            if history:
                key = json.loads(shapes[path])
                subset_counts = Counter(job.model for job in subset)
                key["models"] = [[*item[:-1], subset_counts[model]] for model, item in zip(counts, plan, strict=True)
                                 if model in subset_counts]
                history.measure(group, [json.dumps(key, sort_keys=True)], run,
                                lambda _: all(r.get("inference") in ("native_batch", "individual", "resident") for r in entries),
                                queue_seconds=time.monotonic() - ready_since[path])
            else:
                run()

        # A single lock protects all children. Only the owner publishes the case report.
        with result_directory(case):
            register_inputs(case, getattr(ref, "inputs", None) or complex_identity(ref.sequences))
            with ThreadPoolExecutor(count) as workers:
                list(workers.map(part, range(count)))
        submit_score(path)

    def predict(devices, paths):
        if split:
            try:
                split_case(paths[0], devices)
            except (OSError, RuntimeError, ValueError) as exc:
                fail(rows[paths[0]], "infer", exc)
            return
        ready = {path: refs[path] for path in paths}
        logging.info("Predicting %d complexes (%d model/seed jobs)", len(ready), len(ready) * len(jobs))

        def run():
            predict_cases(root, ready, rows, jobs, alignments, args, on_ready=submit_score,
                          cache=caches[devices], cancelled=cancelled, progress=progress,
                          **({"devices": devices} if devices else {}))
        if history:
            def computed(_):
                return all(r.get("inference") in ("native_batch", "individual", "resident") for p in paths for r in rows[p])
            delay = time.monotonic() - min(ready_since[path] for path in paths)
            history.measure(devices, [shapes[path] for path in paths], run, computed, queue_seconds=delay)
        else:
            run()

    def dispatch_ready():
        idle = list(lanes)
        pending = []
        active = {}
        ended = False
        # Reap GPU processes as soon as inference drains. CPU scoring can
        # continue after the GPU has been returned to the caller.
        with ExitStack() as sessions, ThreadPoolExecutor(len(lanes)) as workers:
            for cache in caches.values():
                sessions.callback(cache.close)
            try:
                while not cancelled.is_set():
                    events = [queue.get()]
                    while True:
                        try:
                            events.append(queue.get_nowait())
                        except Empty:
                            break
                    for kind, data in events:
                        if kind == "ready":
                            pending.extend(data)
                        elif kind == "done":
                            idle.append(active.pop(data))
                            data.result()
                        else:
                            ended = True
                    pending.sort(key=(lambda p: -sum(map(len, refs[p].sequences))) if len(groups) > 1 else None)
                    while pending and idle and not cancelled.is_set():
                        limit = (min(args.batch_size, math.ceil(len(pending) / len(idle)))
                                 if len(groups) > 1 else len(pending))
                        if split:
                            group, paths = idle[0], [pending.pop(0)]
                        elif history:
                            choice = history.choose(idle, [shapes[p] for p in pending])
                            if choice is None:
                                break
                            first, group = choice
                            paths = [p for p in pending if shapes[p] == shapes[pending[first]]][:limit]
                            selected = set(paths)
                            pending = [p for p in pending if p not in selected]
                        else:
                            group = idle[0]
                            paths = balanced_batch(pending, len(idle), limit, refs)
                        idle.remove(group)
                        future = workers.submit(predict, group, paths)
                        active[future] = group
                        future.add_done_callback(lambda f: queue.put(("done", f)))
                    if ended and not pending and not active:
                        return
            except BaseException:
                cancelled.set()
                raise

    with (
        InferenceProgress(sum(map(len, rows.values())), label) as progress,
        ThreadPoolExecutor(args.score_workers) as scoring,
        ThreadPoolExecutor(1) as coordinator,
    ):
        # Profiling, streamed alignments and seed splitting can dispatch several
        # batches even when all cases fit within the configured batch size.
        if ((len(refs) > 1 or len(jobs) > getattr(args, "seed_batch_size", config.SEED_BATCH_SIZE))
                and not getattr(args, "simplefold2_python", None)
                and all(getattr(job, "model", None) == config.SIMPLEFOLD2 for job in jobs)):
            for cache in caches.values():
                cache.worker = BatchWorker()
        dispatcher = coordinator.submit(dispatch_ready)
        try:
            try:
                prepare_cases(root, refs, rows, args, fail, prepare, transform, alignments, enqueue)
            finally:
                queue.put(("end", None))
            dispatcher.result()
            # Cases rejected by reference, MSA or crop checks never reach a GPU worker.
            progress.observe(row for entries in rows.values() for row in entries if row["status"] == "failed")
            # Write reports in the original reference and job order, regardless of completion order.
            return {path: results[path].result() for path in refs if path in results}
        finally:
            cancelled.set()
