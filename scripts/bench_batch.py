"""Stream uncached predictions to the active checkpoint on each GPU lane."""

import json
import logging
import time
from collections import defaultdict
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from itertools import groupby
from pathlib import Path
from threading import Event

if __package__:
    from . import config
    from .localfold_worker import LocalFoldWorker
    from .infer_cuda import (FOLD_ERRORS, CudaRunner, Fold, dispatch_folds, resolve_backend, select_worker,
                             import_prediction, prediction_metadata, resident_folds, reuse_prediction)
    from .simplefold2_runner import BatchWorker
    from .utils import file_sha256
    from .workflow import complex_identity, managed_path, register_inputs, result_directory
else:
    import config
    from localfold_worker import LocalFoldWorker
    from infer_cuda import (FOLD_ERRORS, CudaRunner, Fold, dispatch_folds, resolve_backend, select_worker,
                            import_prediction, prediction_metadata, resident_folds, reuse_prediction)
    from simplefold2_runner import BatchWorker
    from utils import file_sha256
    from workflow import complex_identity, managed_path, register_inputs, result_directory


@dataclass
class BenchFold(Fold):
    reference: Path
    row: dict
    locked_case: Path | None = None
    on_result: Callable | None = None

    def ready(self, root, method):
        structure = self.target / config.STRUCTURE_CIF
        self.row.update(status="predicted", stage="infer", inference=method, prediction=str(structure.relative_to(root)))
        if self.on_result:
            self.on_result(reused=method == "reused")

    def failed(self, error, log):
        self.row.update(status="failed", stage="infer", reason=str(error))
        if self.on_result:
            self.on_result(failed=True)
        print(f"{self.reference.name}: {error}", file=log)


@dataclass
class BatchCache:
    runners: dict = field(default_factory=dict)
    capabilities: dict = field(default_factory=dict)
    digests: dict = field(default_factory=dict)
    worker: BatchWorker | LocalFoldWorker | None = None

    def close(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None

    def digest(self, path):
        if path not in self.digests:
            self.digests[path] = file_sha256(path)
        return self.digests[path]


def pending_folds(root, group, locks, log, *, sources=()):
    """Hold one lock per case, even if several seeds will be published together."""
    pending = []
    first = group[0]
    case = first.target.parent.parent
    try:
        if case != first.locked_case:
            locks.enter_context(result_directory(case))
            register_inputs(case, first.metadata["inputs"])
        first.target.parent.mkdir(exist_ok=True)
    except FOLD_ERRORS as exc:
        for fold in group:
            fold.failed(exc, log)
        return []
    for fold in group:
        try:
            if reuse_prediction(fold.target, fold.metadata, True, fold.sequences):
                fold.ready(root, "reused")
                print(f"Reused {fold.target}", file=log)
            elif any(import_prediction(source, fold, log) for source in sources):
                fold.ready(root, "reused")
            else:
                pending.append(fold)
        except FOLD_ERRORS as exc:
            fold.failed(exc, log)
    return pending


def fold_chunk(root, groups, runner, log, cancelled, devices=None, worker=None):
    # Recheck under the actual publication locks. A concurrent run may have
    # completed some seeds since planning, making their seed sets different.
    with ExitStack() as locks:
        batches = defaultdict(list)
        for group in groups:
            pending = pending_folds(root, group, locks, log)
            if pending:
                batches[tuple(f.seed for f in pending)].append(pending)
        for seeds, batch in batches.items():
            if len(batch) * len(seeds) > 1:
                logging.info("%s: inference batch of %d complexes, seeds %s",
                             batch[0][0].metadata["model"], len(batch), seeds)
            if cancelled and cancelled.is_set():
                raise KeyboardInterrupt
            started = time.monotonic()
            for fold, method, error in dispatch_folds(runner, batch, resume=True, log=log,
                                                      cancelled=cancelled, devices=devices, worker=worker):
                if "infer_seconds" in fold.row:
                    fold.row["infer_seconds"] = round(time.monotonic() - started, 3)
                if error is None:
                    fold.ready(root, method)
                else:
                    fold.failed(error, log)


def stream_resident(root, cases, worker, log, cancelled, notify, seed_limit):
    # A process-wide precision change is only needed once for a ready queue
    # ordered from small to large. Reports retain the original case order.
    if worker.model in config.ESMFOLD2_MODELS:
        cases.sort(key=lambda group: sum(map(len, group[0].sequences)))
    started = {}

    def acquire(group, locks):
        pending = pending_folds(root, group, locks, log)
        if pending:
            started[group[0].reference] = time.monotonic()
        return pending

    def released(fold):
        started.pop(fold.reference, None)
        notify(fold.reference)

    for fold, method, error in resident_folds(worker, cases, log, cancelled or Event(),
                                              acquire=acquire, released=released, seed_limit=seed_limit):
        if "infer_seconds" in fold.row and fold.reference in started:
            fold.row["infer_seconds"] = round(time.monotonic() - started[fold.reference], 3)
        if error is None:
            fold.ready(root, method)
        else:
            fold.failed(error, log)


def case_alignments(ref, alignments, args):
    if getattr(args, "no_msa", False):
        return []
    paths = getattr(ref, "a3ms", None)
    return paths if paths is not None else [alignments[seq] for seq in ref.sequences]


def run_predictions(root, references, rows, jobs, alignments, args, *, on_ready=None, cache=None, cancelled=None,
                    devices=None, locked_case=None, progress=None):
    """Dispatch a set of MSA-ready cases. Notify the scorer only after releasing case locks."""
    seed_limit = getattr(args, "seed_batch_size", config.SEED_BATCH_SIZE)
    own_cache = cache is None
    cache = cache or BatchCache()
    notified = set()

    def notify(path):
        if on_ready and path not in notified and all(r["status"] != "pending" for r in rows[path]):
            notified.add(path)
            on_ready(path)

    gpu_count = len(devices) if devices else 1
    stage = "infer" if devices is None else f"infer-gpu-{args.device_groups.index(devices)}"
    log_path = managed_path(root, config.STAGE_LOG_PATTERN.format(stage=stage))
    with log_path.open("a", encoding="utf-8", buffering=1) as log, ExitStack() as session:
        if own_cache:
            session.callback(cache.close)
        if devices:
            print(f"CUDA_VISIBLE_DEVICES={','.join(devices)}", file=log)
        for model, items in groupby(enumerate(jobs), key=lambda item: item[1].model):
            if cancelled and cancelled.is_set():
                raise KeyboardInterrupt
            if progress:
                progress.start(model)
            indexed = list(items)
            for path in references:
                for index, _ in indexed:
                    row = rows[path][index]
                    if "log" in row:
                        row["log"] = log_path.name
            spec = config.MODELS[model]
            print(f"\nstructppi batch infer\nStart time: {datetime.now().astimezone().isoformat()}\n"
                  f"Model: {model}", file=log)
            try:
                runner = resolve_backend(model, args, cache.runners)
            except FOLD_ERRORS as exc:
                for path in references:
                    for index, _ in indexed:
                        rows[path][index].update(status="failed", stage="infer", reason=str(exc))
                    if progress:
                        progress.observe(rows[path])
                    notify(path)
                logging.error("%s: %s", model, exc)
                print(f"Failed: {exc}\nEnd time: {datetime.now().astimezone().isoformat()}", file=log)
                continue
            info = runner.metadata()
            print(f"Backend: {runner}\nWeights: {info['weights_dir']}", file=log)
            for _, job in indexed:
                params = {**info.get("parameters", spec.inference_defaults), "seed": job.seed}
                print(f"Parameters: {json.dumps(params)}", file=log)
            cases = []
            for path, ref in references.items():
                try:
                    case = getattr(ref, "case_dir", Path(config.BENCH_CASES_DIR) / path.name)
                    folder = case / config.RESULT_DIRS["infer"]
                    a3ms = case_alignments(ref, alignments, args) if spec.supports_msa else []
                    digests = [cache.digest(p) for p in a3ms]
                    identity = getattr(ref, "inputs", None) or complex_identity(ref.sequences)
                    group = []
                    for index, job in indexed:
                        row = rows[path][index]
                        row["stage"] = "infer"
                        target = managed_path(root, folder / job.name)
                        info = prediction_metadata(model, runner, identity, digests, job.seed, gpu_count)
                        if getattr(ref, "trim", None):
                            info["trim"] = ref.trim
                        on_result = partial(progress.finish, id(row)) if progress and progress.active else None
                        group.append(BenchFold(ref.sequences, a3ms, target, info, path, row, locked_case, on_result))
                    sources = getattr(ref, "reuse_dirs", ())
                    if sources or any(f.target.exists() for f in group):
                        with ExitStack() as locks:
                            group = pending_folds(root, group, locks, log, sources=sources)
                    if group:
                        cases.append(group)
                except FOLD_ERRORS as exc:
                    for index, _ in indexed:
                        rows[path][index].update(status="failed", stage="infer", reason=str(exc))
                    if progress:
                        progress.observe(rows[path])
                    print(f"{path.name}: {exc}", file=log)
                notify(path)

            if not cases:
                continue
            cache.worker = select_worker(cache.worker, runner, devices)
            if isinstance(cache.worker, LocalFoldWorker):
                stream_resident(root, cases, cache.worker, log, cancelled, notify, seed_limit)
            elif cache.worker is not None:
                # Finish all requested seeds for this case before moving on.
                for group in cases:
                    for start in range(0, len(group), seed_limit):
                        fold_chunk(root, [group[start:start + seed_limit]], runner, log,
                                   cancelled, devices, cache.worker)
                    notify(group[0].reference)
            else:
                if isinstance(runner, CudaRunner) and gpu_count == 1:
                    print(f"{spec.binary} featuriser unavailable, using the standalone runner", file=log)
                count = min(args.batch_size, len(cases)) if gpu_count == 1 else 1
                seeds = min(seed_limit, max(map(len, cases))) if gpu_count == 1 else 1
                batch_size, width = runner.limits(cache.capabilities, count, seeds)
                batches = defaultdict(list)
                for group in cases:
                    for start in range(0, len(group), width):
                        subset = group[start:start + width]
                        batches[tuple(f.seed for f in subset)].append(subset)
                for groups in batches.values():
                    for start in range(0, len(groups), batch_size):
                        chunk = groups[start:start + batch_size]
                        fold_chunk(root, chunk, runner, log, cancelled, devices)
                        for group in chunk:
                            notify(group[0].reference)
            completed = sum("inference" in rows[path][idx] for path in references for idx, _ in indexed)
            print(f"Completed: {completed}/{len(references) * len(indexed)}\n"
                  f"End time: {datetime.now().astimezone().isoformat()}", file=log)
