"""Bound MSA, GPU and scoring concurrency independently for multi-case workflows."""

import heapq
import json
import logging
import math
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from threading import Event

if __package__:
    from . import cli_options as cli, config
    from .bench_batch import BatchCache, case_alignments, case_length
    from .gpu_profile import shape
    from .gpu_schedule import load_history
    from .infer_cuda import profile_signature
    from .msa_cache import a3m_query, find_cached_alignments
    from .progress import InferenceProgress
    from .simplefold2_runner import BatchWorker
    from .utils import md5_str
    from .workflow import complex_identity, managed_path, register_inputs, result_directory, run_logged_stage
else:
    import cli_options as cli
    import config
    from bench_batch import BatchCache, case_alignments, case_length
    from gpu_profile import shape
    from gpu_schedule import load_history
    from infer_cuda import profile_signature
    from msa_cache import a3m_query, find_cached_alignments
    from progress import InferenceProgress
    from simplefold2_runner import BatchWorker
    from utils import md5_str
    from workflow import complex_identity, managed_path, register_inputs, result_directory, run_logged_stage


def balanced_batch(pending, lanes, limit, refs):
    """Balance the shortest ready wave without changing each lane's queue order."""
    if lanes == 1 or limit == 1:
        batch = pending[:limit]
        del pending[:limit]
        return batch
    wave = pending[:lanes * limit]
    loads = [(0, i) for i in range(lanes)]
    batches = [[] for _ in loads]
    # Place expensive cases first for load balancing only, then restore queue order.
    costs = {p: case_length(refs[p]) ** 2 for p in wave}
    for path in sorted(wave, key=costs.get, reverse=True):
        total, i = heapq.heappop(loads)
        batches[i].append(path)
        if len(batches[i]) < limit:
            heapq.heappush(loads, (total + costs[path], i))
    selected = set(batches[0])
    pending[:len(wave)] = [p for p in wave if p not in selected]
    return [p for p in wave if p in selected]


def prepare_msa(root, refs, args, on_ready):
    sequences = list(dict.fromkeys(seq for ref in refs.values() for seq in ref.sequences))
    filename = "batch_sequences.fa" if (root / "pair_plan.json").exists() else config.BENCH_FASTA_FILENAME
    fasta = managed_path(root, filename)
    fasta.write_text("".join(f">{md5_str(seq)}\n{seq}\n" for seq in sequences), encoding="utf-8")
    options = ["-i", str(fasta), *cli.msa_stage_options(args)]
    code, reason = run_logged_stage("msa", root, options, on_msa=on_ready)
    if code == 130:
        raise KeyboardInterrupt
    return reason


def prepare_cases(root, refs, rows, args, fail, prepare, alignments, publish):
    """Report new individual inputs as well as cases whose inputs are all present."""
    if prepare is None:
        publish(list(refs), [])
        return
    missing = {path: set(ref.sequences) for path, ref in refs.items()}
    waiting = defaultdict(list)
    for path, seqs in missing.items():
        for seq in seqs:
            waiting[seq].append(path)

    def accept(paths):
        ready, arrived = [], []
        for filename in paths:
            path = Path(filename)
            seq = (a3m_query(path) or "").upper()
            if seq not in waiting:
                continue
            alignments[seq] = path
            arrived.append(seq)
            for ref_path in waiting.pop(seq):
                missing[ref_path].remove(seq)
                if not missing[ref_path]:
                    ready.append(ref_path)
        if arrived:
            publish(ready, arrived)

    reason = prepare(root, refs, args, accept)
    if waiting:
        # Recover any alignments published just before a worker exited.
        accept(find_cached_alignments(root / config.RESULT_DIRS["msa"], waiting).values())
    for path, seqs in missing.items():
        if seqs:
            ref = refs[path]
            chains = [chain for chain, seq in zip(ref.chains, ref.sequences) if seq in seqs]
            fail(rows[path], "msa", f"No MSA for chain(s) {', '.join(chains)}. {reason}")


def queue_events(queue):
    """Block for the first event, then drain arrivals before allocating the next wave."""
    yield queue.get()
    while True:
        try:
            yield queue.get_nowait()
        except Empty:
            return


@dataclass
class ReadySchedule:
    refs: dict
    lanes: tuple
    batch_size: int | None
    split: bool
    history: object
    shapes: dict

    def take(self, pending, idle):
        """Return a lane and remove only the cases it can run, preserving length order."""
        if self.split:
            return idle[0], [pending.pop(0)]
        limit = len(pending)
        if self.batch_size is not None:
            limit = min(self.batch_size, math.ceil(len(pending) / len(idle)))
        if not self.history:
            return idle[0], balanced_batch(pending, len(idle), limit, self.refs)
        choice = self.history.choose(idle, (self.shapes[p] for p in pending), ordered=True)
        if choice is None:
            return None
        first, group = choice
        # An MSA depth change ends the batch. Do not bypass a shorter case to fill it.
        key = self.shapes[pending[first]]
        stop = first + 1
        while stop < min(len(pending), first + limit) and self.shapes[pending[stop]] == key:
            stop += 1
        paths = pending[first:stop]
        del pending[first:stop]
        return group, paths

    def dispatch(self, queue, cancelled, caches, predict):
        idle, pending, active = list(self.lanes), [], {}
        ended = False
        # Release GPU processes as soon as inference drains, even if CPU scoring continues.
        with ExitStack() as sessions, ThreadPoolExecutor(len(idle)) as workers:
            for cache in caches.values():
                sessions.callback(cache.close)
            try:
                while not cancelled.is_set():
                    arrivals = False
                    for kind, data in queue_events(queue):
                        if kind == "ready":
                            pending.extend(data)
                            arrivals = True
                        elif kind == "done":
                            idle.append(active.pop(data))
                            data.result()
                        else:
                            ended = True
                    if arrivals:
                        pending.sort(key=lambda p: case_length(self.refs[p]))
                    while pending and idle and not cancelled.is_set():
                        choice = self.take(pending, idle)
                        if choice is None:
                            break
                        group, paths = choice
                        idle.remove(group)
                        future = workers.submit(predict, group, paths)
                        active[future] = group
                        future.add_done_callback(lambda f: queue.put(("done", f)))
                    if ended and not pending and not active:
                        return
            except BaseException:
                cancelled.set()
                raise


def measured_prediction(history, devices, keys, run, entries, since):
    if history is None:
        return run()

    def computed(_):
        return all(row.get("inference") in ("native_batch", "individual", "resident") for row in entries)

    history.measure(devices, keys, run, computed, queue_seconds=time.monotonic() - since)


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

    def enqueue(ready, _arrived=None):
        if ready:
            if history:
                for path in ready:
                    seqs = refs[path].sequences
                    a3ms = case_alignments(refs[path], alignments, args)
                    shapes[path] = shape(seqs, a3ms, plan)
                    ready_since[path] = time.monotonic()
            queue.put(("ready", ready))

    def submit_score(path):
        if score_case is not None and not cancelled.is_set() and any(row["status"] == "predicted" for row in rows[path]):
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

            keys = []
            if history:
                key = json.loads(shapes[path])
                subset_counts = Counter(job.model for job in subset)
                key["models"] = [[*item[:-1], subset_counts[model]] for model, item in zip(counts, plan, strict=True)
                                 if model in subset_counts]
                keys.append(json.dumps(key, sort_keys=True))
            measured_prediction(history, group, keys, run, entries, ready_since.get(path))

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

        since = min(ready_since[path] for path in paths) if history else None
        keys = [shapes[path] for path in paths] if history else []
        entries = (row for path in paths for row in rows[path])
        measured_prediction(history, devices, keys, run, entries, since)

    schedule = ReadySchedule(refs, lanes, args.batch_size if len(groups) > 1 else None, split, history, shapes)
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
        dispatcher = coordinator.submit(schedule.dispatch, queue, cancelled, caches, predict)
        try:
            try:
                # Drain asynchronous preparation before sending the final queue event.
                stage = transform(alignments, enqueue, cancelled) if transform else nullcontext(enqueue)
                with stage as publish:
                    prepare_cases(root, refs, rows, args, fail, prepare, alignments, publish)
            finally:
                queue.put(("end", None))
            dispatcher.result()
            # Cases rejected by reference, MSA or crop checks never reach a GPU worker.
            progress.observe(row for entries in rows.values() for row in entries if row["status"] == "failed")
            # Write reports in the original reference and job order, regardless of completion order.
            return {path: results[path].result() for path in refs if path in results}
        finally:
            cancelled.set()
