"""Stream uncached predictions to the active checkpoint on each GPU lane."""

import json
import logging
import time
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from itertools import groupby, islice
from pathlib import Path
from threading import Event
from typing import TextIO

if __package__:
    from . import config
    from .localfold_worker import LocalFoldWorker
    from .infer_cuda import (FOLD_ERRORS, CudaRunner, Fold, dispatch_folds, resolve_backend, select_worker,
                             import_prediction, prediction_metadata, prediction_template, resident_folds, reuse_prediction)
    from .simplefold2_runner import BatchWorker
    from .utils import file_sha256
    from .workflow import complex_identity, managed_path, register_inputs, result_directory
else:
    import config
    from localfold_worker import LocalFoldWorker
    from infer_cuda import (FOLD_ERRORS, CudaRunner, Fold, dispatch_folds, resolve_backend, select_worker,
                            import_prediction, prediction_metadata, prediction_template, resident_folds, reuse_prediction)
    from simplefold2_runner import BatchWorker
    from utils import file_sha256
    from workflow import complex_identity, managed_path, register_inputs, result_directory


@contextmanager
def benchmark_directory(directory):
    """Protect both bench modes with the same lock and log destination."""
    with result_directory(directory) as root:
        log = managed_path(root, config.STAGE_LOG_PATTERN.format(stage="bench"))
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True,
                            handlers=[logging.FileHandler(log, encoding="utf-8"), logging.StreamHandler()])
        yield root


@dataclass
class BenchFold(Fold):
    reference: Path
    row: dict
    locked_case: Path | None = None
    on_result: Callable | None = None

    def ready(self, root, method):
        name = config.CONTACT_FILENAME if self.metadata.get("output_format") == "contacts" else config.STRUCTURE_CIF
        self.row.update(status="predicted", stage="infer", inference=method,
                        prediction=str((self.target / name).relative_to(root)))
        if self.contact_max is not None and "score" in self.row:
            self.row["score"] = self.contact_max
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


def matching_seeds(groups):
    """Batch adjacent seed lists only, so partial cache hits cannot reorder cases."""
    return groupby(groups, key=lambda group: tuple(f.seed for f in group))


def fold_chunk(root, groups, runner, log, cancelled, devices=None, worker=None):
    # Recheck under the actual publication locks. A concurrent run may have
    # completed some seeds since planning, making their seed sets different.
    with ExitStack() as locks:
        pending = [pending_folds(root, group, locks, log) for group in groups]
        for seeds, compatible in matching_seeds(filter(None, pending)):
            batch = list(compatible)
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


def case_length(case):
    """Count every chain copy in the actual input, after any cropping."""
    return sum(map(len, case.sequences))


def stream_resident(root, cases, worker, log, cancelled, notify, seed_limit):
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


def model_groups(jobs, worker):
    """Use a warm checkpoint first, retaining the original row indices and seed order."""
    groups = {}
    for index, job in enumerate(jobs):
        groups.setdefault(job.model, []).append((index, job))
    if worker is not None and worker.model in groups:
        yield worker.model, groups.pop(worker.model)
    yield from groups.items()


def standalone_chunks(runner, cases, cache, args, gpu_count):
    if gpu_count == 1:
        count = min(args.batch_size, len(cases))
        limit = min(getattr(args, "seed_batch_size", config.SEED_BATCH_SIZE), max(map(len, cases)))
    else:
        count = limit = 1
    batch_size, width = runner.limits(cache.capabilities, count, limit)
    subsets = (group[i:i + width] for group in cases for i in range(0, len(group), width))
    for _, compatible in matching_seeds(subsets):
        while chunk := list(islice(compatible, batch_size)):
            yield chunk


@dataclass
class PredictionBatch:
    """One ready wave on a GPU lane. Its cache can outlive the wave."""

    root: Path
    rows: dict
    alignments: dict
    args: object
    cache: BatchCache
    log: TextIO
    devices: tuple | None
    cancelled: Event | None
    locked_case: Path | None
    progress: object
    on_ready: Callable | None
    notified: set = field(default_factory=set)

    @property
    def gpu_count(self):
        return len(self.devices) if self.devices else 1

    def notify(self, path):
        if self.on_ready and path not in self.notified and all(r["status"] != "pending" for r in self.rows[path]):
            self.notified.add(path)
            self.on_ready(path)

    def fail(self, path, indexed, exc):
        for index, _ in indexed:
            self.rows[path][index].update(status="failed", stage="infer", reason=str(exc))
        if self.progress:
            self.progress.observe(self.rows[path])

    def plan_case(self, path, ref, indexed, template):
        case = getattr(ref, "case_dir", Path(config.BENCH_CASES_DIR) / path.name)
        folder = case / config.RESULT_DIRS["infer"]
        use_msa = config.MODELS[template["model"]].supports_msa
        a3ms = case_alignments(ref, self.alignments, self.args) if use_msa else []
        digests = [self.cache.digest(p) for p in a3ms]
        identity = getattr(ref, "inputs", None) or complex_identity(ref.sequences)
        group = []
        for index, job in indexed:
            row = self.rows[path][index]
            row["stage"] = "infer"
            target = managed_path(self.root, folder / job.name)
            info = prediction_metadata(template, identity, digests, job.seed)
            if getattr(ref, "trim", None):
                info["trim"] = ref.trim
            on_result = partial(self.progress.finish, id(row)) if self.progress and self.progress.active else None
            group.append(BenchFold(ref.sequences, a3ms, target, info, path, row, self.locked_case, on_result))
        sources = getattr(ref, "reuse_dirs", ())
        if sources or any(f.target.exists() for f in group):
            with ExitStack() as locks:
                return pending_folds(self.root, group, locks, self.log, sources=sources)
        return group

    def dispatch(self, runner, cases):
        seed_limit = getattr(self.args, "seed_batch_size", config.SEED_BATCH_SIZE)
        worker = self.cache.worker = select_worker(self.cache.worker, runner, self.devices)
        if isinstance(worker, LocalFoldWorker):
            stream_resident(self.root, cases, worker, self.log, self.cancelled, self.notify, seed_limit)
            return
        if worker is not None:
            for group in cases:
                for start in range(0, len(group), seed_limit):
                    fold_chunk(self.root, [group[start:start + seed_limit]], runner, self.log,
                               self.cancelled, self.devices, worker)
                self.notify(group[0].reference)
            return
        if isinstance(runner, CudaRunner) and self.gpu_count == 1:
            print(f"{runner.binary.name} featuriser unavailable, using the standalone runner", file=self.log)
        for chunk in standalone_chunks(runner, cases, self.cache, self.args, self.gpu_count):
            fold_chunk(self.root, chunk, runner, self.log, self.cancelled, self.devices)
            for group in chunk:
                self.notify(group[0].reference)

    def run_model(self, references, model, indexed):
        if self.progress:
            self.progress.start(model)
        log_name = Path(self.log.name).name
        for path in references:
            for index, _ in indexed:
                row = self.rows[path][index]
                if "log" in row:
                    row["log"] = log_name
        print(f"\nstructppi batch infer\nStart time: {datetime.now().astimezone().isoformat()}\n"
              f"Model: {model}", file=self.log)
        try:
            runner = resolve_backend(model, self.args, self.cache.runners)
            template = prediction_template(model, runner, self.gpu_count)
        except FOLD_ERRORS as exc:
            for path in references:
                self.fail(path, indexed, exc)
                self.notify(path)
            logging.error("%s: %s", model, exc)
            print(f"Failed: {exc}", file=self.log)
            return
        print(f"Checkpoint: {template['checkpoint']}\nBackend: {runner}\nWeights: {template['weights_dir']}", file=self.log)
        for _, job in indexed:
            params = {**template["parameters"], "seed": job.seed}
            print(f"Parameters: {json.dumps(params)}", file=self.log)
        cases = []
        for path, ref in references.items():
            if self.cancelled and self.cancelled.is_set():
                raise KeyboardInterrupt
            try:
                group = self.plan_case(path, ref, indexed, template)
                if group:
                    cases.append(group)
            except FOLD_ERRORS as exc:
                self.fail(path, indexed, exc)
                print(f"{path.name}: {exc}", file=self.log)
            self.notify(path)
        if cases:
            cases.sort(key=lambda group: case_length(group[0]))
            self.dispatch(runner, cases)
        completed = sum("inference" in self.rows[p][i] for p in references for i, _ in indexed)
        print(f"Completed: {completed}/{len(references) * len(indexed)}", file=self.log)


def run_predictions(root, references, rows, jobs, alignments, args, *, on_ready=None, cache=None, cancelled=None,
                    devices=None, locked_case=None, progress=None):
    """Notify the scorer only after releasing case locks. Own at most one checkpoint per lane."""
    stage = "infer" if devices is None else f"infer-gpu-{args.device_groups.index(devices)}"
    log_path = managed_path(root, config.STAGE_LOG_PATTERN.format(stage=stage))
    with log_path.open("a", encoding="utf-8", buffering=1) as log, ExitStack() as session:
        if cache is None:
            cache = BatchCache()
            session.callback(cache.close)
        if devices:
            print(f"CUDA_VISIBLE_DEVICES={','.join(devices)}", file=log)
        batch = PredictionBatch(root, rows, alignments, args, cache, log, devices, cancelled,
                                locked_case, progress, on_ready)
        for model, indexed in model_groups(jobs, cache.worker):
            if cancelled and cancelled.is_set():
                raise KeyboardInterrupt
            batch.run_model(references, model, indexed)
            print(f"End time: {datetime.now().astimezone().isoformat()}", file=log)
