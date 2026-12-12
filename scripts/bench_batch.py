"""Dispatch structural predictions for a batch of prepared reference complexes."""

import json
import logging
import os
import shlex
import subprocess
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from Bio.PDB.PDBExceptions import PDBConstructionException

if __package__:
    from . import config
    from .infer_cuda import (find_binary, model_command, prediction_metadata, publish_prediction,
                             reuse_prediction, run_model)
    from .utils import file_sha256
    from .workflow import complex_identity, managed_path, register_inputs, result_directory
else:
    import config
    from infer_cuda import (find_binary, model_command, prediction_metadata, publish_prediction,
                            reuse_prediction, run_model)
    from utils import file_sha256
    from workflow import complex_identity, managed_path, register_inputs, result_directory


FOLD_ERRORS = (OSError, ValueError, RuntimeError, PDBConstructionException)


@dataclass
class Fold:
    sequences: tuple[str, ...]
    alignments: list[Path]
    target: Path
    metadata: dict
    row: dict

    def ready(self, root, method):
        structure = self.target / config.STRUCTURE_CIF
        self.row.update(status="predicted", stage="dockq", inference=method, prediction=str(structure.relative_to(root)))

    def failed(self, error, log):
        self.row.update(status="failed", reason=str(error))
        print(f"{self.row['reference']}: {error}", file=log)


def supports_batch(binary):
    help_text = subprocess.run([binary, "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, errors="replace")
    return help_text.returncode == 0 and "--batch=" in help_text.stdout


def native_batch(root, folds, binary, weights, log):
    """Publish a successful batch atomically per prediction. Retry unfinished outputs separately."""
    info = folds[0].metadata
    model = info["model"]
    filename = f"{config.STRUCTURE_STEM}.{config.MODELS[model].output_format}"
    retry = []
    with TemporaryDirectory(prefix=".bench-batch-", dir=root) as temp:
        work = Path(temp)
        lines = []
        for index, fold in enumerate(folds):
            # Relative, numeric paths also work on backends whose batch format uses commas and whitespace.
            folder = Path(str(index))
            out = folder / "result" / filename
            (work / out.parent).mkdir(parents=True)
            a3ms = []
            for number, source in enumerate(fold.alignments):
                local = folder / f"{number}.a3m"
                (work / local).symlink_to(source)
                a3ms.append(str(local))
            lines.append(f"{out} --sequence={':'.join(fold.sequences)} --a3m={','.join(a3ms)}")
            print(f"  line {index+1}: {fold.row['reference']} -> {fold.target}", file=log)
        manifest = work / "batch.txt"
        manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
        command = [*model_command(model, binary, weights, info["parameters"]), "--batch=batch.txt"]
        print(shlex.join(command), file=log, flush=True)
        run = subprocess.run(command, cwd=work, stdout=log, stderr=subprocess.STDOUT)
        if run.returncode:
            print(f"Batch exit code {run.returncode}. Retrying individual predictions.", file=log, flush=True)
            return folds
        for index, fold in enumerate(folds):
            try:
                publish_prediction(work / str(index) / "result", fold.target, fold.metadata)
                fold.ready(root, "native_batch")
            except FOLD_ERRORS as exc:
                print(f"{fold.row['reference']}: incomplete batch output ({exc}). Retrying.", file=log)
                retry.append(fold)
    return retry


def fold_chunk(root, folds, binary, weights, batch, log):
    with ExitStack() as locks:
        pending = []
        for fold in folds:
            try:
                case = fold.target.parent.parent
                locks.enter_context(result_directory(case))
                register_inputs(case, fold.metadata["inputs"])
                fold.target.parent.mkdir(exist_ok=True)
                if reuse_prediction(fold.target, fold.metadata, resume=True):
                    fold.ready(root, "reused")
                    print(f"Reused {fold.target}", file=log)
                else:
                    pending.append(fold)
            except FOLD_ERRORS as exc:
                fold.failed(exc, log)
        if len(pending) > 1 and batch:
            logging.info("%s: native CUDA batch of %d complexes", pending[0].target.name, len(pending))
            try:
                pending = native_batch(root, pending, binary, weights, log)
            except FOLD_ERRORS as exc:
                print(f"Batch failed: {exc}. Retrying remaining predictions.", file=log)
                pending = [fold for fold in pending if fold.row["status"] == "pending"]
        for fold in pending:
            print(f"Individual prediction: {fold.row['reference']} -> {fold.target}", file=log)
            try:
                run_model(fold.metadata["model"], binary, fold.sequences, fold.alignments, fold.target,
                          weights, fold.metadata, resume=True, log=log)
                fold.ready(root, "individual")
            except FOLD_ERRORS as exc:
                fold.failed(exc, log)


def run_predictions(root, references, rows, jobs, alignments, args):
    cuda_dir = args.cuda_dir or os.environ.get(config.CUDA_DIR_ENV)
    cuda_dir = Path(cuda_dir) if cuda_dir else None
    weights = (args.weights_dir or config.WEIGHTS_DIR).expanduser().resolve()
    capabilities, digests = {}, {}
    log_path = managed_path(root, config.STAGE_LOG_PATTERN.format(stage="infer"))
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        for job_index, job in enumerate(jobs):
            started = datetime.now().astimezone()
            parameters = {**config.MODELS[job.model].inference_defaults, "seed": job.seed}
            print(f"\nstructppi bench infer\nStart time: {started.isoformat()}\nModel: {job.model}\n"
                  f"Parameters: {json.dumps(parameters)}\nWeights: {weights}", file=log)
            try:
                binary = find_binary(config.MODELS[job.model].binary, cuda_dir)
                if len(references) > 1 and args.batch_size > 1 and binary not in capabilities:
                    capabilities[binary] = supports_batch(binary)
            except FOLD_ERRORS as exc:
                for path in references:
                    rows[path][job_index].update(status="failed", stage="infer", reason=str(exc))
                logging.error("%s: %s", job.name, exc)
                print(f"Failed: {exc}\nEnd time: {datetime.now().astimezone().isoformat()}", file=log)
                continue
            print(f"Backend: {binary}", file=log)
            folds = []
            for path, ref in references.items():
                row = rows[path][job_index]
                row["stage"] = "infer"
                try:
                    folder = Path(config.BENCH_CASES_DIR) / path.name / config.RESULT_DIRS["infer"]
                    target = managed_path(root, folder / job.name)
                    a3ms = [alignments[seq] for seq in ref.sequences]
                    for a3m in a3ms:
                        if a3m not in digests:
                            digests[a3m] = file_sha256(a3m)
                    info = prediction_metadata(job.model, binary, complex_identity(ref.sequences),
                                               [digests[p] for p in a3ms], weights, job.seed)
                    folds.append(Fold(ref.sequences, a3ms, target, info, row))
                except FOLD_ERRORS as exc:
                    row.update(status="failed", reason=str(exc))
                    print(f"{path.name}: {exc}", file=log)
            for start in range(0, len(folds), args.batch_size):
                chunk = folds[start:start + args.batch_size]
                fold_chunk(root, chunk, binary, weights, capabilities.get(binary, False), log)
            completed = sum(rows[path][job_index]["status"] == "predicted" for path in references)
            print(f"Completed: {completed}/{len(references)}\nEnd time: {datetime.now().astimezone().isoformat()}", file=log)
