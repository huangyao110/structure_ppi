"""Batch-predict the protein complex in each PDB/mmCIF file and score its native interfaces."""

import argparse
import io
import json
import logging
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from statistics import mean
from tempfile import TemporaryDirectory
from threading import Event, Lock
from typing import TextIO

if __package__:
    from . import config
    from .gpu_profile import shape
    from .gpu_schedule import add_gpu_arguments, device_groups, load_history
    from .bench_batch import BatchCache, run_predictions
    from .infer_cuda import check_sharded_backends, find_binary
    from .msa_cache import a3m_query, find_cached_alignments
    from .run_report import predictions, write_table
    from .utils import file_sha256, md5_str, scoring_environment
    from .workflow import (add_score_workers, add_seed_argument, add_seed_batch_size, complex_identity,
                           managed_path, register_inputs, result_directory, run_logged_stage)
else:
    import config
    from gpu_profile import shape
    from gpu_schedule import add_gpu_arguments, device_groups, load_history
    from bench_batch import BatchCache, run_predictions
    from infer_cuda import check_sharded_backends, find_binary
    from msa_cache import a3m_query, find_cached_alignments
    from run_report import predictions, write_table
    from utils import file_sha256, md5_str, scoring_environment
    from workflow import (add_score_workers, add_seed_argument, add_seed_batch_size, complex_identity,
                           managed_path, register_inputs, result_directory, run_logged_stage)


METRICS = ("DockQ", "fnat", "iRMSD", "LRMSD")
FIELDS = ("reference", "reference_sha256", "n_chains", "chains", "sequence_sources", "chain1", "chain2",
          "sequence1_source", "sequence2_source", "model", "seed", "status", "stage", "inference", "n_interfaces",
          *METRICS, "chain_map", "model_chain1", "model_chain2", "prediction", "reason")
INTERFACE_FIELDS = ("reference", "model", "seed", "chain1", "chain2", "model_chain1", "model_chain2", *METRICS)


def reference_files(path: Path) -> list[Path]:
    path = path.expanduser().absolute()
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in config.BENCH_STRUCTURE_SUFFIXES)
        if files:
            return files
        raise ValueError(f"No PDB or mmCIF files in {path}")
    if not path.is_file() or path.suffix.lower() not in config.BENCH_STRUCTURE_SUFFIXES:
        raise ValueError(f"Expected a PDB/mmCIF file or directory: {path}")
    return [path]


def dockq_executable(requested: Path | None) -> str:
    local = Path(sys.executable).parent / "DockQ"
    candidate = requested.expanduser() if requested else local
    binary = shutil.which(str(candidate)) if requested or local.is_file() else shutil.which("DockQ")
    hint = ("Install the benchmark extra in Python 3.11/3.12 with python -m pip install '.[bench]', "
            "or specify a working DockQ 2 executable with --dockq-bin.")
    if not binary:
        raise ValueError(f"DockQ executable not found. {hint}")
    binary = str(Path(binary).absolute())
    probe = subprocess.run([binary, "--help"], capture_output=True, text=True, errors="replace",
                           env=scoring_environment())
    if probe.returncode or "--json" not in probe.stdout:
        diagnostics = (probe.stderr.strip() or probe.stdout.strip()).splitlines()
        detail = diagnostics[-1] if diagnostics else "missing --json support"
        raise ValueError(f"DockQ preflight failed for {binary}: {detail}. {hint}")
    return binary


def dockq_score(binary: str, predicted: Path, native: Path, reference, log: TextIO) -> tuple[dict, list[dict]]:
    labels = reference.labels
    options = []
    if all(len(label) == 1 for label in labels):
        fixed = "".join(label for label, seq in zip(labels, reference.sequences) if reference.sequences.count(seq) == 1)
        # DockQ optimizes equivalent copies together across the complete complex.
        if len(fixed) == len(labels):
            options = ["--mapping", f"{fixed}:{fixed}"]
        elif fixed:
            options = ["--mapping", f"{fixed}*:{fixed}*"]
        else:
            options = ["--mapping", ":" + "".join(labels)]
    with TemporaryDirectory(prefix=".dockq-", dir=native.parent) as temporary:
        out = Path(temporary) / "score.json"
        command = [binary, str(predicted), str(native), *options, "--n_cpu", "1",
                   "--short", "--json", str(out)]
        print(f"\n{datetime.now().astimezone().isoformat()}  {shlex.join(command)}", file=log, flush=True)
        proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                              env=scoring_environment())
        print(proc.stdout, f"Exit code: {proc.returncode}", sep="\n", file=log, flush=True)
        if proc.returncode or not out.is_file():
            detail = proc.stdout.strip().splitlines()
            raise ValueError(detail[-1] if detail else f"DockQ returned {proc.returncode} without a result")
        result = json.loads(out.read_text(encoding="utf-8"))
    if not isinstance(result, dict) or not isinstance(result.get("best_mapping"), dict) or not isinstance(result.get("best_result"), dict):
        raise ValueError("Invalid DockQ JSON: missing chain mapping or interface results")
    mapping = result["best_mapping"]
    if set(mapping) != set(labels) or len(set(mapping.values())) != len(labels):
        raise ValueError("DockQ did not map all the protein chains in the complex")
    authors = {mapping[label]: author for label, author in zip(labels, reference.chains)}
    interfaces = []
    for interface in result["best_result"].values():
        metrics = {key: float(interface[key]) for key in METRICS}
        if not all(math.isfinite(value) for value in metrics.values()) or not 0 <= metrics["DockQ"] <= 1:
            raise ValueError("DockQ produced invalid interface metrics")
        first, second = interface["chain1"], interface["chain2"]
        interfaces.append(dict(chain1=authors[first], chain2=authors[second], model_chain1=first,
                               model_chain2=second, **metrics))
    score = float(result["GlobalDockQ"])
    if not interfaces or not 0 <= score <= 1:
        raise ValueError("DockQ did not return a valid global score over native interfaces")
    chain_map = {author: model for model, author in authors.items()}
    summary = dict(DockQ=score, n_interfaces=len(interfaces), chain_map=json.dumps(chain_map, ensure_ascii=False))
    if len(labels) == 2:
        summary.update({k: interfaces[0][k] for k in METRICS[1:]},
                       model_chain1=mapping[labels[0]], model_chain2=mapping[labels[1]])
    return summary, interfaces


def fail(rows, stage, reason):
    for row in rows:
        row.update(stage=stage, status="failed", reason=str(reason))
    if rows:
        logging.error("%s [%s] %s", rows[0]["reference"], stage, reason)


def prepare_references(root, rows, chains):
    if __package__:
        from .bench_reference import extract_reference
    else:
        from bench_reference import extract_reference

    prepared = {}
    for path, entries in rows.items():
        try:
            digest = file_sha256(path)
            for row in entries:
                row["reference_sha256"] = digest
            ref, native = extract_reference(path, chains)
            case = managed_path(root, Path(config.BENCH_CASES_DIR) / path.name)
            with result_directory(case), TemporaryDirectory(prefix=".native-", dir=case) as temp:
                register_inputs(case, complex_identity(ref.sequences))
                staged = Path(temp)
                native.make_mmcif_document().write_file(str(staged / config.BENCH_NATIVE_FILENAME))
                if len(ref.chains) == 2:
                    for role, sequence in zip(("query", "target"), ref.sequences):
                        (staged / f"{role}.fa").write_text(f">{role}\n{sequence}\n", encoding="utf-8")
                else:
                    fasta = "".join(f">{label} {author}\n{seq}\n"
                                    for label, author, seq in zip(ref.labels, ref.chains, ref.sequences))
                    (staged / config.BENCH_CHAINS_FASTA).write_text(fasta, encoding="utf-8")
                for file in staged.iterdir():
                    file.replace(managed_path(case, file.name))
            for row in entries:
                row.update(stage="setup", n_chains=len(ref.chains), chains=json.dumps(ref.chains, ensure_ascii=False),
                           sequence_sources=json.dumps(ref.sources))
                if len(ref.chains) == 2:
                    row.update(chain1=ref.chains[0], chain2=ref.chains[1],
                               sequence1_source=ref.sources[0], sequence2_source=ref.sources[1])
            prepared[path] = ref
        except (OSError, ValueError, RuntimeError) as exc:
            fail(entries, "reference", exc)
    return prepared


def prepare_msa(root, refs, args, on_ready):
    sequences = list(dict.fromkeys(seq for ref in refs.values() for seq in ref.sequences))
    fasta = managed_path(root, config.BENCH_FASTA_FILENAME)
    fasta.write_text("".join(f">{md5_str(seq)}\n{seq}\n" for seq in sequences), encoding="utf-8")
    options = ["-i", str(fasta), "--cpu", str(args.msa_cpu), "--timeout", str(args.msa_timeout)]
    if args.msa_server:
        options += ["--msa-server", args.msa_server]
    if args.msa_dir:
        options += ["--msa-dir", str(args.msa_dir)]
    code, reason = run_logged_stage("msa", root, options, on_msa=on_ready)
    if code == 130:
        raise KeyboardInterrupt
    return reason


def score_case(root, path, ref, entries, binary, log, log_lock, cancelled):
    """Serialize scores within one case lock, allowing independent cases to run concurrently."""
    details = []
    case_log = io.StringIO()
    ready = [row for row in entries if row["status"] == "predicted"]
    try:
        case = managed_path(root, Path(config.BENCH_CASES_DIR) / path.name)
        with result_directory(case):
            for row in ready:
                if cancelled.is_set():
                    break
                try:
                    predicted = managed_path(root, row["prediction"])
                    metrics, interfaces = dockq_score(binary, predicted, case / config.BENCH_NATIVE_FILENAME, ref, case_log)
                    row.update(status="ok", **metrics)
                    source = {key: row[key] for key in ("reference", "model", "seed")}
                    details.extend({**source, **interface} for interface in interfaces)
                    logging.info("%s %s seed %d DockQ %.4f over %d interface(s)",
                                 path.name, row["model"], row["seed"], metrics["DockQ"], len(interfaces))
                except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                    fail([row], "dockq", exc)
    except (OSError, RuntimeError, ValueError) as exc:
        fail(ready, "dockq", exc)
    finally:
        with log_lock:
            log.write(case_log.getvalue())
            log.flush()
    return details


def run_pipeline(root, refs, rows, jobs, args, binary, interfaces):
    """Give each ready case to one GPU group and score it as soon as its lock is released."""
    missing = {path: set(ref.sequences) for path, ref in refs.items()}
    waiting = defaultdict(list)
    for path, seqs in missing.items():
        for seq in seqs:
            waiting[seq].append(path)
    alignments = {}
    groups = getattr(args, "device_groups", (None,))
    queue = Queue()
    results = {}
    log_lock = Lock()
    cancelled = Event()
    history = load_history(args, groups) if getattr(args, "gpu_profile", None) else None
    shapes = {}
    ready_since = {}
    plan = []
    if history:
        cuda_dir = args.cuda_dir or os.environ.get(config.CUDA_DIR_ENV)
        for model in dict.fromkeys(job.model for job in jobs):
            spec = config.MODELS[model]
            try:
                executable = find_binary(spec.binary, Path(cuda_dir) if cuda_dir else None)
                version = executable.stat().st_mtime_ns
            except OSError:
                version = None
            params = {k: v for k, v in spec.inference_defaults.items() if k != "seed"}
            if args.gpus_per_fold > 1:
                params["gpus"] = args.gpus_per_fold
            plan.append((spec.checkpoint, version, params, sum(job.model == model for job in jobs)))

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
                    ready.append(ref_path)
        if ready:
            if history:
                for path in ready:
                    seqs = refs[path].sequences
                    shapes[path] = shape(seqs, [alignments[s] for s in seqs], plan)
                    ready_since[path] = time.monotonic()
            queue.put(("ready", ready))

    def submit_score(path):
        if not cancelled.is_set() and any(row["status"] == "predicted" for row in rows[path]):
            queued = time.monotonic()

            def score():
                if history:
                    logging.info("%s: DockQ queue wait %.3fs", path.name, time.monotonic() - queued)
                return score_case(root, path, refs[path], rows[path], binary, log, log_lock, cancelled)

            results[path] = scoring.submit(score)

    caches = {group: BatchCache() for group in groups}

    def predict(devices, paths):
        ready = {path: refs[path] for path in paths}
        logging.info("Predicting %d complexes (%d model/seed jobs)", len(ready), len(ready) * len(jobs))

        def run():
            run_predictions(root, ready, rows, jobs, alignments, args, on_ready=submit_score,
                            cache=caches[devices], cancelled=cancelled, **({"devices": devices} if devices else {}))
        if history:
            def computed(_):
                return all(r.get("inference") in ("native_batch", "individual") for p in paths for r in rows[p])
            delay = time.monotonic() - min(ready_since[path] for path in paths)
            history.measure(devices, [shapes[path] for path in paths], run, computed, queue_seconds=delay)
        else:
            run()

    def dispatch_ready():
        idle = list(groups)
        pending = []
        active = {}
        ended = False
        with ThreadPoolExecutor(len(groups)) as workers:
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
                        if history:
                            choice = history.choose(idle, [shapes[p] for p in pending])
                            if choice is None:
                                break
                            first, group = choice
                            paths = [p for p in pending if shapes[p] == shapes[pending[first]]][:limit]
                            selected = set(paths)
                            pending = [p for p in pending if p not in selected]
                        else:
                            group = idle[0]
                            paths, pending = pending[:limit], pending[limit:]
                        idle.remove(group)
                        future = workers.submit(predict, group, paths)
                        active[future] = group
                        future.add_done_callback(lambda f: queue.put(("done", f)))
                    if ended and not pending and not active:
                        return
            except BaseException:
                cancelled.set()
                raise

    log_path = managed_path(root, config.STAGE_LOG_PATTERN.format(stage="dockq"))
    with (
        log_path.open("a", encoding="utf-8") as log,
        ThreadPoolExecutor(args.score_workers) as scoring,
        ThreadPoolExecutor(1) as coordinator,
    ):
        dispatcher = coordinator.submit(dispatch_ready)
        try:
            try:
                reason = prepare_msa(root, refs, args, accept)
                if waiting:
                    # Recover any alignments published just before a worker exited.
                    accept(find_cached_alignments(root / config.RESULT_DIRS["msa"], waiting).values())
                for path, seqs in missing.items():
                    if seqs:
                        ref = refs[path]
                        chains = [chain for chain, seq in zip(ref.chains, ref.sequences) if seq in seqs]
                        fail(rows[path], "msa", f"No MSA for chain(s) {', '.join(chains)}. {reason}")
            finally:
                queue.put(("end", None))
            dispatcher.result()
            # Write reports in the original reference and job order, regardless of completion order.
            for path in refs:
                if path in results:
                    interfaces.extend(results[path].result())
        finally:
            cancelled.set()


def write_reports(root, rows, jobs, interfaces):
    write_table(managed_path(root, config.BENCH_RESULTS_FILENAME), FIELDS,
                (row for entries in rows.values() for row in entries))
    write_table(managed_path(root, config.BENCH_INTERFACES_FILENAME), INTERFACE_FIELDS, interfaces)
    common = {p for p, entries in rows.items() if all(row["status"] == "ok" for row in entries)}
    summary = []
    for index, job in enumerate(jobs):
        scores = [entries[index]["DockQ"] for entries in rows.values() if entries[index]["status"] == "ok"]
        shared = [rows[p][index]["DockQ"] for p in common]
        summary.append(dict(model=job.model, seed=job.seed, n_reference=len(rows), n_scored=len(scores),
                            mean_DockQ=mean(scores) if scores else "", n_common=len(shared),
                            mean_DockQ_common=mean(shared) if shared else ""))
    write_table(managed_path(root, config.BENCH_SUMMARY_FILENAME), summary[0].keys(), summary)


def benchmark(root, files, jobs, args):
    rows = {path: [dict(reference=path.name, model=job.model, seed=job.seed, status="pending", stage="reference")
                   for job in jobs] for path in files}
    interfaces = []
    try:
        write_reports(root, rows, jobs, interfaces)
        refs = prepare_references(root, rows, args.chains)
        if refs:
            binary = dockq_executable(args.dockq_bin)
            for path in refs:
                for row in rows[path]:
                    row["stage"] = "msa"
            run_pipeline(root, refs, rows, jobs, args, binary, interfaces)
    except (ImportError, OSError, ValueError, RuntimeError, KeyboardInterrupt) as exc:
        reason = ("Install the benchmark extra with python -m pip install '.[bench]'"
                  if isinstance(exc, ModuleNotFoundError) and exc.name == "gemmi" else str(exc) or "Interrupted")
        for entries in rows.values():
            for row in entries:
                if row["status"] in ("pending", "predicted"):
                    row.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", reason=reason)
        if isinstance(exc, KeyboardInterrupt):
            return 130
        logging.error("%s", reason)
    finally:
        write_reports(root, rows, jobs, interfaces)
    total = len(files) * len(jobs)
    ok = sum(row["status"] == "ok" for entries in rows.values() for row in entries)
    logging.info("Scored %d/%d predictions. Results: %s", ok, total, root / config.BENCH_RESULTS_FILENAME)
    return int(ok != total)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="structppi bench", description=__doc__)
    parser.add_argument("-i", "--input", type=Path, required=True, help="参考 PDB/mmCIF 文件或包含这些文件的目录")
    parser.add_argument("-o", "--output", "--result-dir", dest="result_dir", type=Path, required=True, help="基准结果目录")
    parser.add_argument("--chains", nargs="+", metavar="ID", help="可选。仅评估指定的蛋白链，默认读取各文件的全部蛋白链")
    parser.add_argument("--model", choices=(*config.MODELS, "all"), action="append",
                        help=f"可重复指定模型，默认 {config.BENCH_DEFAULT_MODEL}")
    add_seed_argument(parser)
    add_seed_batch_size(parser)
    add_gpu_arguments(parser)
    add_score_workers(parser)
    parser.add_argument("--batch-size", type=int, default=config.BENCH_BATCH_SIZE, metavar="N",
                        help="每个模型和种子一次最多提交多少个复合物，默认 %(default)s")
    parser.add_argument("--msa-dir", type=Path, help="复用已有 A3M，按序列匹配，缺少时自动获取")
    parser.add_argument("--msa-server", help="指定 ColabFold 兼容服务")
    parser.add_argument("--msa-cpu", type=int, default=config.MSA_WORKERS, help="并发 MSA 任务数")
    parser.add_argument("--msa-timeout", type=int, default=config.MSA_TIMEOUT, help="每条序列每个服务的超时秒数")
    parser.add_argument("--cuda-dir", type=Path, help="colabfold-cuda 可执行文件目录")
    parser.add_argument("--weights-dir", type=Path, help="推理模型的权重目录")
    parser.add_argument("--dockq-bin", type=Path, help="DockQ 2 可执行文件路径，可来自独立环境")
    args = parser.parse_args(argv)
    if args.chains and len(args.chains) < 2:
        parser.error("--chains requires at least two distinct chain IDs")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.msa_cpu < 1 or args.msa_timeout < 1:
        parser.error("--msa-cpu and --msa-timeout must be positive")
    if args.msa_dir:
        args.msa_dir = args.msa_dir.expanduser().resolve()
        if not args.msa_dir.is_dir():
            parser.error(f"MSA cache directory does not exist: {args.msa_dir}")
    try:
        files = reference_files(args.input)
        jobs = list(predictions(args.model or [config.BENCH_DEFAULT_MODEL], args.seed))
        args.device_groups = device_groups(args, {job.model for job in jobs})
        if args.gpus_per_fold > 1:
            check_sharded_backends({job.model for job in jobs}, args.cuda_dir)
        with result_directory(args.result_dir) as root:
            log = managed_path(root, config.STAGE_LOG_PATTERN.format(stage="bench"))
            logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                                handlers=[logging.FileHandler(log, encoding="utf-8"), logging.StreamHandler()], force=True)
            logging.info("structppi %s bench: %d reference(s), %d prediction(s) per reference",
                         config.__version__, len(files), len(jobs))
            return benchmark(root, files, jobs, args)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"bench: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
