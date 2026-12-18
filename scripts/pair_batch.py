"""Unique ordered pairs, resumable batch execution and per-pair run reports."""

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from queue import Queue

if __package__:
    from . import cli_options as cli, config
    from .bench_batch import case_length, run_predictions
    from .case_pipeline import prepare_msa, run_cases
    from .infer_cuda import trimmed_inputs
    from .run_report import FIELDS, RunReport, write_table
    from .trim_disorder import crop_workers, trim_pair, trim_session
    from .utils import sha256_str, write_json
    from .workflow import managed_path, pair_identity, register_inputs, result_directory, run_logged_stage
else:
    import cli_options as cli
    import config
    from bench_batch import case_length, run_predictions
    from case_pipeline import prepare_msa, run_cases
    from infer_cuda import trimmed_inputs
    from run_report import FIELDS, RunReport, write_table
    from trim_disorder import crop_workers, trim_pair, trim_session
    from utils import sha256_str, write_json
    from workflow import managed_path, pair_identity, register_inputs, result_directory, run_logged_stage


def record_plan(root, queries, targets, settings, *, compatible=None, check_only=False):
    """Pair ordinals identify input records only within one immutable ordered plan."""
    path = managed_path(root, "pair_plan.json")
    plan = {"schema": 1, "settings": settings,
            "queries": [[key, sha256_str(seq)] for key, seq in queries],
            "targets": [[key, sha256_str(seq)] for key, seq in targets]}
    if path.exists():
        previous = json.loads(path.read_text())
        if (compatible and isinstance(previous, dict) and isinstance(previous.get("settings"), dict)
                and compatible(previous["settings"], settings)):
            previous["settings"] = settings
        if previous != plan:
            raise ValueError(f"Inputs or settings changed in {path}. Choose a new --result-dir.")
    else:
        for name in ("pairs", "pairs.tsv", "pair_tasks.tsv", "selected", "simplefold2", "screen.tsv", "contacts", config.INPUTS_FILENAME,
                     config.BENCH_RESULTS_FILENAME, config.RESULT_DIRS["infer"]):
            if managed_path(root, name).exists():
                raise ValueError(f"Existing results without a matching pair plan in {root}")
        if not check_only:
            write_json(path, plan)


def pair_plan(root, queries, targets, labels):
    unique, by_sequence, aliases = {}, {}, {}
    for i, pair in enumerate(zip(queries, targets, strict=True), 1):
        name = f"pair_{i:09d}"
        key = tuple(s for _, s in pair)
        canonical = by_sequence.setdefault(key, name)
        if name == canonical:
            unique[name] = pair
        else:
            aliases[name] = (canonical, pair)

    def records():
        for i, ((q, qs), (t, ts)) in enumerate(zip(queries, targets, strict=True), 1):
            yield dict(pair=f"pair_{i:09d}", canonical_pair=by_sequence[qs, ts], query=q, target=t, label=labels[i - 1])
    write_table(managed_path(root, "pairs.tsv"), ("pair", "canonical_pair", "query", "target", "label"), records())
    return unique, aliases


@dataclass
class Pair:
    sequences: tuple[str, str]
    case_dir: Path
    inputs: dict
    chains = ("query", "target")
    a3ms: list | None = None
    trim: dict | None = None
    reuse_dirs: tuple[Path, ...] = ()


def export_pair(root, folder, pair):
    directory = managed_path(root, folder)
    directory.mkdir(parents=True, exist_ok=True)
    for role, (name, sequence) in zip(Pair.chains, pair):
        path = managed_path(directory, f"{role}.fa")
        path.write_text(f">{name}\n{sequence}\n", encoding="utf-8")
    return directory


def crop_pair(root, ref, alignments, session):
    case = managed_path(root, ref.case_dir)
    options = ["--msa-dir", str(root / config.RESULT_DIRS["msa"])]

    def run(emit):
        try:
            register_inputs(case, ref.inputs)
            sources = [alignments[seq] for seq in ref.sequences]
            trim_pair(ref.sequences, sources, managed_path(case, config.RESULT_DIRS["trim"]), session=session, emit=emit)
            ref.sequences, ref.a3ms, ref.trim = trimmed_inputs(case, ref.inputs, emit=emit)
        except (KeyError, TypeError, RuntimeError) as exc:
            raise ValueError(str(exc)) from exc
        return 0

    with result_directory(case):
        code, reason = run_logged_stage("trim", case, options, batch=True, operation=run)
        if code == 130:
            raise KeyboardInterrupt
        if code:
            raise ValueError(reason)


@contextmanager
def crop_pairs(root, refs, rows, fail, workers, alignments, enqueue, cancelled, *, export=False):
    """Crop distinct inputs on arrival, then publish pairs as their dependencies finish."""
    count = len({seq for ref in refs.values() for seq in ref.sequences})
    workers = crop_workers(workers, count)
    logging.info("Crop: %d distinct chains, %d pairs, up to %d concurrent chains", count, len(refs), workers)
    existing = {path for path, ref in refs.items() if (root / ref.case_dir / config.RESULT_DIRS["trim"]).exists()}
    cached = {seq for path in existing for seq in refs[path].sequences}
    dependencies = {}
    finished = Queue()
    submitted = 0

    def crop(path):
        if cancelled.is_set():
            return
        ref = refs[path]
        try:
            if export:
                export_pair(root, ref.case_dir, zip(Pair.chains, ref.sequences))
            crop_pair(root, ref, alignments, session)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            fail(rows[path], "trim", exc)
            return
        if not cancelled.is_set():
            enqueue([path])

    def start(path):
        task = pool.submit(crop, path)
        task.add_done_callback(finished.put)
        return task

    def after_inputs(path, waiting):
        # A long shared chain must not occupy every pair worker while it runs.
        if cancelled.is_set():
            finished.put(None)
        elif waiting:
            waiting.pop().add_done_callback(lambda _: after_inputs(path, waiting))
        else:
            start(path)

    def submit(ready, arrived):
        nonlocal submitted
        for seq in sorted(arrived, key=len):
            if cancelled.is_set():
                return
            if seq not in cached:
                try:
                    dependencies[seq] = session.prefetch(seq, alignments[seq])
                except (OSError, ValueError, RuntimeError):
                    # The pair stage reports invalid inputs with roles and a per-case log.
                    continue
        fresh = []
        for path in ready:
            if cancelled.is_set():
                return
            if path in existing:
                sequences = refs[path].sequences
                check = start(path)
                submitted += 1
                for seq in sequences:
                    dependencies.setdefault(seq, check)
            else:
                fresh.append(path)
        for path in sorted(fresh, key=lambda p: case_length(refs[p])):
            waiting = {dependencies[s] for s in refs[path].sequences if s in dependencies}
            after_inputs(path, waiting)
            submitted += 1

    with trim_session(root, workers) as session:
        pool = ThreadPoolExecutor(workers, thread_name_prefix="trim-pair")
        try:
            yield submit
            for _ in range(submitted):
                task = finished.get()
                if task is not None:
                    task.result()
            logging.info("Crop: %d chain calculations, %d persistent cache hits, %d chains from verified pairs",
                         session.computed, session.hits, len(session.chains) - session.computed - session.hits)
        except BaseException:
            cancelled.set()
            raise
        finally:
            pool.shutdown(cancel_futures=True)


def run_pairs(root, pairs, jobs, args, *, selected=False, prepared_alignments=None):
    started = time.monotonic()
    write_json(managed_path(root, "batch_metrics.json"), {"complete": False, "allocated_gpu_hours": 0})
    refs, rows, reports = {}, {}, {}
    trim = getattr(args, "trim_disorder", False)
    for name, pair in pairs.items():
        path = Path(name)
        folder = Path("selected" if selected else "pairs") / name
        export_pair(root, folder, pair)
        case = folder / "af" if selected else folder
        sequences = tuple(seq for _, seq in pair)
        refs[path] = Pair(sequences, case, pair_identity(sequences))
        if prepared_alignments is not None:
            refs[path].a3ms = [prepared_alignments[seq] for seq in sequences]
        with result_directory(managed_path(root, case)) as directory:
            register_inputs(directory, refs[path].inputs)
            reports[path] = RunReport.start(directory, pair[0][0], pair[1][0], trim, jobs)
        rows[path] = [dict(status="pending", stage="msa", infer_seconds="") for _ in jobs]

    def fail(entries, stage, reason):
        for row in entries:
            row.update(status="failed", stage=stage, reason=str(reason))

    def update(path):
        report = reports[path]
        for entry, job in zip(rows[path], jobs):
            row = report.rows[job.name]
            if row["status"] != "pending":
                continue
            if entry["status"] == "predicted":
                row.update(stage="infer", status="ready", infer_seconds=entry["infer_seconds"],
                           inference="reused" if entry["inference"] == "reused" else "computed")
            else:
                row.update(stage=entry["stage"], status="failed", reason=entry.get("reason", "Interrupted"))

    def score(path, cancelled):
        report = reports[path]
        with result_directory(report.root):
            update(path)
            options = cli.score_stage_options(args, workers=1)
            code, reason = run_logged_stage("score", report.root, options, report=report, current_jobs=True,
                                            batch=True)
            if code == 130:
                raise KeyboardInterrupt
            if code and all(row["status"] == "ok" for row in report.rows.values()):
                raise RuntimeError(reason)

    def tasks():
        for path, report in reports.items():
            for row in report.rows.values():
                structure = str(refs[path].case_dir / row["structure"]) if row["structure"] else ""
                yield {**row, "pair": path.name, "structure": structure}

    table = managed_path(root, "pair_tasks.tsv")
    write_table(table, ("pair", *FIELDS), tasks())
    try:
        needs_msa = trim or (prepared_alignments is None and not getattr(args, "no_msa", False))
        prepare = prepare_msa if needs_msa else None
        crop = partial(crop_pairs, root, refs, rows, fail, args.crop_workers) if trim else None
        run_cases(root, refs, rows, jobs, args, score, fail, prepare=prepare,
                  predict_cases=run_predictions, transform=crop,
                  label="Refine" if selected else "Inference")
    finally:
        for path, report in reports.items():
            if any(row["status"] == "pending" for row in report.rows.values()):
                with result_directory(report.root):
                    update(path)
                    for row in report.rows.values():
                        if row["status"] == "ready":
                            row.update(status="interrupted", reason="Scoring interrupted")
                    report.save()
        write_table(table, ("pair", *FIELDS), tasks())
        elapsed = time.monotonic() - started
        total = len(pairs) * len(jobs)
        completed = sum(row["status"] == "ok" for row in tasks())
        reused = sum(row["inference"] == "reused" for row in tasks())
        fresh = sum(row["status"] == "ok" and row["inference"] == "computed" for row in tasks())
        devices = sum(len(group) if group else 1 for group in args.device_groups)
        write_json(managed_path(root, "batch_metrics.json"), dict(
            pairs=len(pairs), planned=total, completed=completed, complete=total == completed, reused=reused, computed_ok=fresh,
            wall_seconds=elapsed, devices=devices, allocated_gpu_hours=elapsed * devices / 3600,
            computed_ok_per_gpu_hour=3600 * fresh / (elapsed * devices) if elapsed else None))
    print(f"Completed {completed}/{total} predictions with scores. Report: {table}", flush=True)
    return int(completed != total)


def infer_table(root, table, jobs, args):
    """Predict listed pairs with local alignments only, without running the scorer."""
    if __package__:
        from .msa_cache import find_cached_alignments
        from .pair_inputs import prediction_columns
    else:
        from msa_cache import find_cached_alignments
        from pair_inputs import prediction_columns

    queries, targets, labels = prediction_columns(table)
    settings = dict(mode="infer", pairing="rows", msa=not args.no_msa, trim=args.trim_disorder)
    record_plan(root, queries, targets, settings)
    pairs, _ = pair_plan(root, queries, targets, labels)
    refs, tasks = {}, {}
    for name, pair in pairs.items():
        path = Path(name)
        chains = tuple(seq for _, seq in pair)
        refs[path] = Pair(chains, Path("pairs") / path, pair_identity(chains))
        tasks[path] = [dict(pair=name, model=job.model, seed=job.seed, status="pending", stage="msa")
                       for job in jobs]

    def prepare(root, refs, args, accept):
        source = (args.msa_dir or root / config.RESULT_DIRS["msa"]).expanduser()
        accept(find_cached_alignments(source, (s for ref in refs.values() for s in ref.sequences)).values())
        return f"Missing local alignment in {source}"

    def fail(entries, stage, reason):
        for row in entries:
            row.update(status="failed", stage=stage, reason=str(reason))

    crop = partial(crop_pairs, root, refs, tasks, fail, args.crop_workers, export=True) if args.trim_disorder else None
    args.score_workers = 1
    try:
        run_cases(root, refs, tasks, jobs, args, None, fail, predict_cases=run_predictions,
                  prepare=prepare if crop or not args.no_msa else None, transform=crop)
    finally:
        fields = ("pair", "model", "seed", "status", "stage", "inference", "prediction", "reason")
        rows = [{k: row.get(k, "") for k in fields} for entries in tasks.values() for row in entries]
        write_table(managed_path(root, "pair_tasks.tsv"), fields, rows)
    completed = sum(row["status"] == "predicted" for row in rows)
    print(f"Completed {completed}/{len(rows)} predictions. Report: {root / 'pair_tasks.tsv'}")
    return int(completed != len(rows))
