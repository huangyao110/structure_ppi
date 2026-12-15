"""Group uncached reference predictions by checkpoint and compatible seed sets."""

import json
import logging
import os
import time
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime
from itertools import groupby
from pathlib import Path

if __package__:
    from . import config
    from .infer_cuda import (FOLD_ERRORS, Fold, backend_help, dispatch_folds, find_binary,
                             prediction_metadata, reuse_prediction, seed_group_size)
    from .utils import file_sha256
    from .workflow import complex_identity, managed_path, register_inputs, result_directory
else:
    import config
    from infer_cuda import (FOLD_ERRORS, Fold, backend_help, dispatch_folds, find_binary,
                            prediction_metadata, reuse_prediction, seed_group_size)
    from utils import file_sha256
    from workflow import complex_identity, managed_path, register_inputs, result_directory


@dataclass
class BenchFold(Fold):
    reference: Path
    row: dict
    locked_case: Path | None = None

    def ready(self, root, method):
        structure = self.target / config.STRUCTURE_CIF
        self.row.update(status="predicted", stage="infer", inference=method, prediction=str(structure.relative_to(root)))

    def failed(self, error, log):
        self.row.update(status="failed", stage="infer", reason=str(error))
        print(f"{self.reference.name}: {error}", file=log)


@dataclass
class BatchCache:
    capabilities: dict = field(default_factory=dict)
    digests: dict = field(default_factory=dict)

    def digest(self, path):
        if path not in self.digests:
            self.digests[path] = file_sha256(path)
        return self.digests[path]


def pending_folds(root, group, locks, log):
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
            else:
                pending.append(fold)
        except FOLD_ERRORS as exc:
            fold.failed(exc, log)
    return pending


def fold_chunk(root, groups, binary, weights, log, cancelled, devices=None):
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
                logging.info("%s: native CUDA batch of %d complexes, seeds %s",
                             batch[0][0].metadata["model"], len(batch), seeds)
            if cancelled and cancelled.is_set():
                raise KeyboardInterrupt
            started = time.monotonic()
            for fold, method, error in dispatch_folds(binary, weights, batch, resume=True, log=log,
                                                      cancelled=cancelled, devices=devices):
                if "infer_seconds" in fold.row:
                    fold.row["infer_seconds"] = round(time.monotonic() - started, 3)
                if error is None:
                    fold.ready(root, method)
                else:
                    fold.failed(error, log)


def run_predictions(root, references, rows, jobs, alignments, args, *, on_ready=None, cache=None, cancelled=None,
                    devices=None, locked_case=None):
    """Dispatch a set of MSA-ready cases. Notify the scorer only after releasing case locks."""
    cuda_dir = args.cuda_dir or os.environ.get(config.CUDA_DIR_ENV)
    cuda_dir = Path(cuda_dir) if cuda_dir else None
    weights = (args.weights_dir or config.WEIGHTS_DIR).expanduser().resolve()
    seed_limit = getattr(args, "seed_batch_size", config.SEED_BATCH_SIZE)
    cache = cache or BatchCache()
    notified = set()

    def notify(path):
        if on_ready and path not in notified and all(r["status"] != "pending" for r in rows[path]):
            notified.add(path)
            on_ready(path)

    gpu_count = len(devices) if devices else 1
    stage = "infer" if devices is None else f"infer-gpu-{args.device_groups.index(devices)}"
    log_path = managed_path(root, config.STAGE_LOG_PATTERN.format(stage=stage))
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        if devices:
            print(f"CUDA_VISIBLE_DEVICES={','.join(devices)}", file=log)
        for model, items in groupby(enumerate(jobs), key=lambda item: item[1].model):
            if cancelled and cancelled.is_set():
                raise KeyboardInterrupt
            indexed = list(items)
            for path in references:
                for index, _ in indexed:
                    row = rows[path][index]
                    if "log" in row:
                        row["log"] = log_path.name
            spec = config.MODELS[model]
            print(f"\nstructppi batch infer\nStart time: {datetime.now().astimezone().isoformat()}\n"
                  f"Model: {model}\nWeights: {weights}", file=log)
            for _, job in indexed:
                params = {**spec.inference_defaults, "seed": job.seed}
                print(f"Parameters: {json.dumps(params)}", file=log)
            try:
                binary = find_binary(spec.binary, cuda_dir)
            except FOLD_ERRORS as exc:
                for path in references:
                    for index, _ in indexed:
                        rows[path][index].update(status="failed", stage="infer", reason=str(exc))
                    notify(path)
                logging.error("%s: %s", model, exc)
                print(f"Failed: {exc}\nEnd time: {datetime.now().astimezone().isoformat()}", file=log)
                continue
            print(f"Backend: {binary}", file=log)
            cases = []
            for path, ref in references.items():
                try:
                    case = getattr(ref, "case_dir", Path(config.BENCH_CASES_DIR) / path.name)
                    folder = case / config.RESULT_DIRS["infer"]
                    a3ms = getattr(ref, "a3ms", None)
                    if a3ms is None:
                        a3ms = [alignments[seq] for seq in ref.sequences]
                    digests = [cache.digest(p) for p in a3ms]
                    identity = getattr(ref, "inputs", None) or complex_identity(ref.sequences)
                    group = []
                    for index, job in indexed:
                        row = rows[path][index]
                        row["stage"] = "infer"
                        target = managed_path(root, folder / job.name)
                        info = prediction_metadata(model, binary, identity, digests, weights, job.seed, gpu_count)
                        if getattr(ref, "trim", None):
                            info["trim"] = ref.trim
                        group.append(BenchFold(ref.sequences, a3ms, target, info, path, row, locked_case))
                    if any(f.target.exists() for f in group):
                        with ExitStack() as locks:
                            group = pending_folds(root, group, locks, log)
                    if group:
                        cases.append(group)
                except FOLD_ERRORS as exc:
                    for index, _ in indexed:
                        rows[path][index].update(status="failed", stage="infer", reason=str(exc))
                    print(f"{path.name}: {exc}", file=log)
                notify(path)

            can_group = (len(cases) > 1 and args.batch_size > 1) or (
                spec.binary != "cf-af2" and seed_limit > 1 and any(len(group) > 1 for group in cases))
            if can_group and binary not in cache.capabilities:
                cache.capabilities[binary] = backend_help(binary)
            help_text = cache.capabilities.get(binary, "")
            batch_size = args.batch_size if "--batch=" in help_text else 1
            width = seed_group_size(model, help_text, seed_limit)
            if gpu_count > 1:
                batch_size = width = 1
            batches = defaultdict(list)
            for group in cases:
                for start in range(0, len(group), width):
                    subset = group[start:start + width]
                    batches[tuple(f.seed for f in subset)].append(subset)
            for groups in batches.values():
                for start in range(0, len(groups), batch_size):
                    chunk = groups[start:start + batch_size]
                    fold_chunk(root, chunk, binary, weights, log, cancelled, devices)
                    for group in chunk:
                        notify(group[0].reference)
            completed = sum("inference" in rows[path][idx] for path in references for idx, _ in indexed)
            print(f"Completed: {completed}/{len(references) * len(indexed)}\n"
                  f"End time: {datetime.now().astimezone().isoformat()}", file=log)
