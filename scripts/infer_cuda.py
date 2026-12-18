"""Run local CUDA structure inference for one query–target protein pair."""

import argparse
import errno
import fcntl
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import copy_context
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from uuid import uuid4

if __package__:
    from . import cli_options as cli, config, simplefold2_runner
    from .ef2_worker import FP8_FALLBACK, Ef2Worker
    from .localfold_worker import LocalFoldWorker
    from .gpu_profile import shape
    from .gpu_schedule import device_groups, dispatch, gpu_run, load_history
    from .progress import InferenceProgress, console
    from .prediction_io import artifact_digests, publish_prediction, validate_prediction, weight_identity
    from .msa_cache import find_cached_alignments
    from .pair_inputs import prediction_rows
    from .utils import file_sha256, protein_records, write_json
    from .run_report import predictions, task_event
    from .workflow import (PARTIAL_INFERENCE, add_output_arguments, managed_path, pair_identity,
                           register_pair, result_directory, run_individual_stage, run_stage, trim_options)
else:
    import cli_options as cli
    import config
    import simplefold2_runner
    from ef2_worker import FP8_FALLBACK, Ef2Worker
    from localfold_worker import LocalFoldWorker
    from gpu_profile import shape
    from gpu_schedule import device_groups, dispatch, gpu_run, load_history
    from progress import InferenceProgress, console
    from prediction_io import artifact_digests, publish_prediction, validate_prediction, weight_identity
    from msa_cache import find_cached_alignments
    from pair_inputs import prediction_rows
    from utils import file_sha256, protein_records, write_json
    from run_report import predictions, task_event
    from workflow import (PARTIAL_INFERENCE, add_output_arguments, managed_path, pair_identity,
                           register_pair, result_directory, run_individual_stage, run_stage, trim_options)


CONFIDENCE_NAMES = (config.CONFIDENCE_FILENAME, config.CONFIDENCE_SUMMARY_FILENAME)
FOLD_ERRORS = (OSError, ValueError, RuntimeError)


@dataclass
class Fold:
    sequences: tuple[str, ...]
    alignments: list[Path]
    target: Path
    metadata: dict
    contact_max: float | None = field(default=None, init=False)

    @property
    def seed(self):
        return self.metadata["parameters"]["seed"]


def backend_help(binary):
    try:
        proc = subprocess.run([binary, "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace", timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return proc.stdout if proc.returncode == 0 else ""


def check_sharded_backends(models, cuda_dir):
    checkout = cuda_dir or os.environ.get(config.CUDA_DIR_ENV)
    for name in sorted({config.MODELS[model].binary for model in models}):
        binary = find_binary(name, Path(checkout) if checkout else None)
        if "--gpus=" not in backend_help(binary):
            raise ValueError(f"{binary} does not advertise --gpus=N")


def inference_devices(args, models):
    """Validate the same GPU plan for every entry point, without probing binaries for a dry run."""
    groups = device_groups(args, models)
    if args.gpus_per_fold > 1 and not getattr(args, "dry_run", False):
        check_sharded_backends(models, args.cuda_dir)
    return groups


def seed_group_size(model, help_text, limit):
    spec = config.MODELS[model]
    if spec.binary == "cf-af3" and "--seeds=" in help_text and spec.inference_defaults.get("samples") == 1:
        return limit
    if spec.binary == "cf-ef2" and "--seed=" in help_text.partition("--batch=")[2]:
        return limit
    return 1


def seed_batches(plans, lanes):
    if lanes == 1:
        return [(runner, folds[i:i + limit]) for runner, folds, limit in plans
                for i in range(0, len(folds), limit)]
    counts = [math.ceil(len(folds) / limit) for _, folds, limit in plans]
    # Add calls only to use otherwise idle GPUs. Balance both the short
    # last batch and the splits, e.g. eight seeds on three cards run as 3/3/2.
    while plans and sum(counts) < lanes:
        i = max(range(len(plans)), key=lambda j: len(plans[j][1]) / counts[j])
        if counts[i] == len(plans[i][1]):
            break
        counts[i] += 1
    batches = []
    for (runner, folds, _), count in zip(plans, counts):
        for i in range(count):
            batches.append((runner, folds[i * len(folds) // count:(i + 1) * len(folds) // count]))
    return sorted(batches, key=lambda item: len(item[1]), reverse=True)


def read_chain(path: Path) -> str:
    records = protein_records(path)
    if len(records) != 1:
        raise ValueError(f"{path} must contain exactly one FASTA sequence")
    return records[0][1]


def find_alignments(msa_dir: Path, chains: tuple[str, str]) -> list[Path]:
    msa_dir = msa_dir.expanduser()
    if not msa_dir.is_dir():
        raise FileNotFoundError(f"MSA directory not found: {msa_dir}. Run msa first, provide --msa-dir, "
                                "or explicitly use --no-msa for sequence-only prediction.")
    cached = find_cached_alignments(msa_dir, chains)
    alignments = []
    for role, sequence in zip(("query (chain A)", "target (chain B)"), chains):
        if sequence not in cached:
            raise FileNotFoundError(f"No {config.A3M_FILENAME} matching {role} in {msa_dir}; run msa, provide --msa-dir or use --no-msa")
        alignments.append(cached[sequence])
    return alignments


def find_binary(name: str, checkout: Path | None) -> Path:
    candidate = checkout.expanduser().resolve() / name if checkout is not None else name
    binary = shutil.which(candidate)
    if binary is None:
        raise FileNotFoundError(f"Cannot execute {candidate}; provide a built colabfold-cuda checkout with --cuda-dir")
    return Path(binary).resolve()


@dataclass
class CudaRunner:
    """Adapt a colabfold-cuda executable to the per-model inference queue."""

    model: str
    binary: Path
    weights: Path
    contacts_only: bool = False

    def __str__(self):
        return str(self.binary)

    def metadata(self):
        spec = config.MODELS[self.model]
        info = dict(checkpoint=spec.checkpoint, binary=str(self.binary),
                    binary_mtime_ns=self.binary.stat().st_mtime_ns, weights_dir=str(self.weights))
        if self.contacts_only:
            info.update(output_format="contacts", parameters={
                k: v for k, v in spec.inference_defaults.items() if k in ("seed", "recycles", "passes")
            })
        return info

    def resident_worker(self, devices):
        cls = Ef2Worker if self.model in config.ESMFOLD2_MODELS else LocalFoldWorker
        worker = cls.create(self.binary, self.weights, devices, self.model)
        if self.contacts_only:
            if worker is None:
                raise RuntimeError("Contact maps require the resident CUDA worker and its featuriser")
            worker.contacts_only = True
        return worker

    def limits(self, capabilities, batch_size, seed_limit):
        if batch_size > 1 or (seed_limit > 1 and config.MODELS[self.model].binary != "cf-af2"):
            if self.binary not in capabilities:
                capabilities[self.binary] = backend_help(self.binary)
        help_text = capabilities.get(self.binary, "")
        return batch_size if "--batch=" in help_text else 1, seed_group_size(self.model, help_text, seed_limit)

    def run(self, groups, devices, cancelled, log, resume, worker=None):
        if worker is not None:
            yield from resident_folds(worker, groups, log, cancelled)
            return
        if self.contacts_only:
            raise RuntimeError("Contact maps require a resident CUDA worker")
        with ExitStack() as locks:
            try:
                locks.enter_context(prepare_weights(self.model, self.weights, devices, cancelled))
            except FOLD_ERRORS as exc:
                for group in groups:
                    for fold in group:
                        yield fold, "individual", exc
                return
            yield from run_folds(self.binary, self.weights, groups, resume, log, cancelled, devices)


def resolve_backend(model, args, runners):
    """Share one runner per model across all device lanes in this workflow."""
    if model not in runners:
        spec = config.MODELS[model]
        if model in config.ESMFOLD2_MODELS and getattr(args, "backend", None) == "python":
            if __package__:
                from .esmfold2_runner import PythonEsmRunner
            else:
                from esmfold2_runner import PythonEsmRunner
            runner = PythonEsmRunner(args, model)
        elif spec.backend == "simplefold2":
            runner = simplefold2_runner.SimpleFold2Runner(args)
        else:
            native = os.environ.get(config.PROTENIX_DIR_ENV) if model in config.PROTENIX_MODELS else None
            checkout = args.cuda_dir or native or os.environ.get(config.CUDA_DIR_ENV)
            binary = find_binary(spec.binary, Path(checkout) if checkout else None)
            runner = CudaRunner(model, binary, config.weights_dir(args.weights_dir),
                                contacts_only=getattr(args, "contacts", False))
        runners.setdefault(model, runner)
    return runners[model]


def profile_signature(model, args, runners, seed_count):
    """Group performance samples by checkpoint, runtime and compute parameters."""
    spec = config.MODELS[model]
    params = {k: v for k, v in spec.inference_defaults.items() if k != "seed"}
    if args.gpus_per_fold > 1:
        params["gpus"] = args.gpus_per_fold
    try:
        info = resolve_backend(model, args, runners).metadata()
    except FOLD_ERRORS:
        # Planning must not abort other models when a backend is unavailable.
        return spec.checkpoint, None, params, seed_count
    if "parameters" in info:
        params = info["parameters"].copy()
    backend = info.get("backend", {})
    params.update({key: backend[key] for key in ("sampler", "offload_plm", "precision", "max_msa") if key in backend})
    return info["checkpoint"], info["binary_mtime_ns"], params, seed_count


def prediction_template(model, runner, gpu_count=1):
    """Snapshot the backend and checkpoint once per model in a ready batch."""
    info = runner.metadata()
    parameters = dict(info.pop("parameters", config.MODELS[model].inference_defaults))
    if gpu_count > 1:
        parameters["gpus"] = gpu_count
    weights = weight_identity(model, Path(info["weights_dir"]), info["checkpoint"], info.get("backend"))
    return dict(info, model=model, parameters=parameters, weights=weights)


def prediction_metadata(template, inputs, alignment_digests, seed):
    return dict(template, inputs=inputs, alignments=alignment_digests,
                parameters={**template["parameters"], "seed": seed})


def recorded_execution(requested, previous):
    """The automatic precision fallback is a recorded outcome of the same CUDA request."""
    if (requested.get("model") in config.ESMFOLD2_MODELS and "backend" not in requested
            and previous.get("execution") == FP8_FALLBACK):
        return {**requested, "execution": FP8_FALLBACK}
    return requested


def import_prediction(case, fold, log):
    """Copy only a matching, verified prediction. Never repair or rename source files."""
    model = fold.metadata["model"]
    seeded = config.SEEDED_PREDICTION_PATTERN.format(model=model, seed=fold.seed)
    # The default seed can be recorded with or without an explicit seed suffix.
    for name in dict.fromkeys((fold.target.name, seeded, model)):
        source = case / config.RESULT_DIRS["infer"] / name
        try:
            manifest = managed_path(source, config.PREDICTION_FILENAME)
            if not manifest.is_file():
                continue
            record = json.loads(manifest.read_bytes())
            if not isinstance(record, dict) or not isinstance(record.get("artifacts"), dict):
                continue
            requested = recorded_execution(fold.metadata, record)
            expected = {**requested, "artifacts": record["artifacts"]}
            if record != expected:
                if model != config.SIMPLEFOLD2 or not simplefold2_runner.compatible_prediction(record, expected):
                    continue
                # Keep the originating runtime's fingerprint on a verified
                # compatible copy. Publication still rechecks weights and bytes.
                requested = {k: v for k, v in record.items() if k != "artifacts"}
            fmt = requested.get("output_format", config.MODELS[model].output_format)
            files = ((config.CONTACT_FILENAME,) if fmt == "contacts" else
                     (f"{config.STRUCTURE_STEM}.{fmt}", *CONFIDENCE_NAMES))
            # Native PDBs have no digest of their own. Rebuild their CIF and
            # require both the source and reconstructed CIF to match the manifest.
            if fmt == "pdb":
                cif = managed_path(source, config.STRUCTURE_CIF)
                if not cif.is_file() or file_sha256(cif) != record["artifacts"].get(cif.name):
                    raise ValueError("source structure checksum mismatch")
            with TemporaryDirectory(prefix=config.PREDICTION_WORK_PREFIX, dir=fold.target.parent) as tmp:
                work, ready = Path(tmp) / "work", Path(tmp) / "ready"
                work.mkdir()
                for filename in files:
                    path = managed_path(source, filename)
                    if not path.is_file():
                        raise ValueError(f"missing source file {filename}")
                    shutil.copyfile(path, work / filename)
                contact_max = publish_prediction(work, ready, requested, fold.sequences)
                if json.loads((ready / config.PREDICTION_FILENAME).read_bytes()) != record:
                    raise ValueError("prediction checksum or weight mismatch")
                ready.rename(fold.target)
                fold.contact_max = contact_max
            print(f"Reused {fold.target} from {source}", file=log)
            return True
        except FOLD_ERRORS as exc:
            if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT, errno.EROFS):
                # Recomputing on the GPU cannot fix an unwritable destination.
                raise
            print(f"Skipping reuse from {source}: {exc}", file=log)
    return False


def reuse_prediction(target: Path, prediction_info: dict, resume: bool, sequences) -> bool:
    if not target.exists() and not target.is_symlink():
        return False
    info_file = target / config.PREDICTION_FILENAME
    if resume and not target.is_symlink() and info_file.is_file() and not info_file.is_symlink():
        previous = json.loads(info_file.read_text(encoding="utf-8"))
        if not isinstance(previous, dict) or "parameters" not in previous:
            raise FileExistsError(f"Legacy prediction has no recorded parameters: {target}. "
                                  "Use --seed N for a separate prediction or choose a new --result-dir.")
        if previous.get("checkpoint") != prediction_info.get("checkpoint"):
            raise FileExistsError(f"{target} contains {previous.get('checkpoint')}, "
                                  f"requested {prediction_info.get('checkpoint')}. Use a new --result-dir.")
        expected = previous.pop("artifacts", None)
        weights = previous.pop("weights", None)
        requested = recorded_execution(prediction_info, previous).copy()
        current = requested.pop("weights")
        if previous == requested or (requested.get("model") == config.SIMPLEFOLD2
                                     and simplefold2_runner.compatible_prediction(previous, requested)):
            try:
                if weights is not None and weights != current:
                    raise ValueError("checkpoint files changed")
                digests = artifact_digests(target, requested.get("output_format"))
                if expected is None:
                    if requested.get("output_format") == "contacts":
                        raise ValueError("missing contact map checksum")
                    # Older manifests predate publication validation.
                    validate_prediction(target, sequences)
                elif digests != expected:
                    raise ValueError("artifact checksum mismatch")
            except (OSError, ValueError) as exc:
                backup = target.with_name(f"{config.PREDICTION_WORK_PREFIX}invalid-{target.name}-{uuid4().hex}")
                target.rename(backup)
                console(f"Quarantined {target.name} at {backup}: {exc}")
                return False
            if expected is None or weights is None:
                write_json(info_file, {**requested, "weights": current, "artifacts": digests})
            console(f"Reused {target.name}: {target}", detail=resume)
            return True
    raise FileExistsError(f"Model output already exists without a matching completed prediction: {target}. "
                          "Use a new --result-dir for this model.")


def model_command(model, binary, weights_dir, parameters):
    spec = config.MODELS[model]
    options = parameters.copy()
    if spec.binary == "cf-af3":
        # The fold's seed is separate from the featuriser's conformer seed.
        options["seeds"] = options.pop("seed")
    return [str(binary), f"--model={spec.checkpoint}", f"--weights-dir={weights_dir}",
            *(f"--{key}={value}" for key, value in options.items())]


def input_flags(work, folder, chains, alignments):
    flags = [f"--sequence={':'.join(chains)}"]
    if alignments:
        if len(alignments) != len(chains):
            raise ValueError("Expected one alignment for each chain")
        names = ["A.a3m", "B.a3m"] if len(chains) == 2 else [f"chain{i}.a3m" for i in range(1, len(chains) + 1)]
        paths = [folder / name for name in names]
        for local, source in zip(paths, alignments):
            try:
                (work / local).symlink_to(source.resolve(strict=True))
            except OSError:
                shutil.copyfile(source, work / local)
        flags.append("--a3m=" + ",".join(map(str, paths)))
    return flags


def stage_seed_sample(source, result, stem):
    """Give a cf-af3 sample the filenames and mmCIF identifiers of an individual run."""
    for name in (config.STRUCTURE_CIF, *CONFIDENCE_NAMES):
        path = source / (stem + name.removeprefix(config.STRUCTURE_STEM))
        if path.is_symlink():
            raise ValueError(f"Expected a regular sample file: {path}")
        path.rename(result / name)
    structure = result / config.STRUCTURE_CIF
    header = f"data_{stem}\n#\n_entry.id {stem}\n".encode()
    content = structure.read_bytes()
    if content.startswith(header):
        structure.write_bytes(header.replace(stem.encode(), config.STRUCTURE_STEM.encode()) + content[len(header):])


def native_predictions(binary, weights, groups, log=None, *, devices=None, cancelled=None):
    """One model, one or more cases, the same ordered seeds for every case.

    cf-af3 writes a ranked winner plus separate seed files. Only the latter
    belong in seed-specific directories. cf-ef2 takes a seed on each line.
    """
    first = groups[0][0]
    model = first.metadata["model"]
    spec = config.MODELS[model]
    seeds = [fold.seed for fold in groups[0]]
    params = first.metadata["parameters"].copy()
    split = spec.binary == "cf-af3" and len(seeds) > 1
    if split:
        params["seed"] = ",".join(map(str, seeds))
    elif len(seeds) > 1:
        del params["seed"]
    command = model_command(model, binary, weights, params)
    filename = f"{config.STRUCTURE_STEM}.{spec.output_format}"
    lines = []
    outputs = []
    with TemporaryDirectory(prefix=config.PREDICTION_WORK_PREFIX, dir=first.target.parent) as tmp:
        work = Path(tmp)
        for i, group in enumerate(groups):
            if [fold.seed for fold in group] != seeds:
                raise ValueError("Native batch contains different seed sets")
            folder = Path(str(i))
            (work / folder).mkdir()
            flags = input_flags(work, folder, group[0].sequences, group[0].alignments)
            for k, fold in enumerate(group):
                result = folder / str(k)
                (work / result).mkdir()
                outputs.append((fold, work / result, work / folder if split else None))
                if split and k:
                    continue
                out = (folder if split else result) / filename
                if split and len(groups) == 1:
                    command.extend([*flags, f"--out={out}"])
                else:
                    options = [*flags]
                    if not split and len(seeds) > 1:
                        options.append(f"--seed={fold.seed}")
                    lines.append(" ".join([str(out), *options]))
                    print(f"  line {len(lines)}: {fold.target}", file=log, flush=True)
        if lines:
            (work / "batch.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            command.append("--batch=batch.txt")
        print(f"Native {model}: {len(groups)} case(s), seeds {seeds}", file=log, flush=True)
        proc = gpu_run(command, devices, cancelled, cwd=work, stdout=log, stderr=subprocess.STDOUT if log else None)
        if proc.returncode in (-2, 130):
            raise KeyboardInterrupt
        if proc.returncode:
            print(f"Batch exit code {proc.returncode}. Checking completed outputs.", file=log, flush=True)
        for fold, result, source in outputs:
            try:
                if source:
                    stem = f"{config.STRUCTURE_STEM}_seed{fold.seed}_sample0"
                    stage_seed_sample(source, result, stem)
                publish_prediction(result, fold.target, fold.metadata, fold.sequences)
            except FOLD_ERRORS as exc:
                print(f"Retrying {fold.target} individually: {exc}", file=log, flush=True)
            else:
                yield fold


@contextmanager
def prepare_weights(model, weights, devices, cancelled):
    # The pinned AF3/EF2 loader unpacks to per-PID staging directories, but a
    # second concurrent rename to the finished nonempty directory fails.
    markers = [weights / (name + ".raw/done") for name in config.MODELS[model].weight_files
               if name.endswith((".npz", ".zst"))]
    if devices is None or all(marker.is_file() for marker in markers):
        yield
        return
    weights.mkdir(parents=True, exist_ok=True)
    # Different ESMFold2 variants can start on different GPUs with the same cold ESM-C cache.
    lock_name = "esmfold2" if model in config.ESMFOLD2_MODELS else model
    with (weights / f".structppi-{lock_name}.lock").open("a") as lock:
        while not all(marker.is_file() for marker in markers):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if cancelled.wait(0.2):
                    raise KeyboardInterrupt
        yield


def dispatch_folds(runner, groups, resume, log=None, *, cancelled=None, devices=None, worker=None):
    options = {"worker": worker} if worker is not None else {}
    yield from runner.run(groups, devices, cancelled or Event(), log, resume, **options)


def select_worker(current, runner, devices):
    """One live model per lane. A checkpoint switch must release the old GPU process first."""
    if current is not None:
        if current.model == getattr(runner, "model", None):
            return current
        current.close()
    if isinstance(runner, (CudaRunner, simplefold2_runner.SimpleFold2Runner)):
        return runner.resident_worker(devices)
    return None


def resident_request(worker, inputs, result, folds, cancelled, log):
    """Send one complex, retaining the original seed list on cf-af3."""
    # The first GPU request can lazily unpack the same bundle on multiple lanes.
    cold = worker.child is None
    with prepare_weights(worker.model, worker.weights, worker.devices, cancelled) if cold else nullcontext():
        if len(folds) == 1:
            worker.predict(inputs, result, folds[0], cancelled, log)
        else:
            try:
                worker.predict(inputs, result, folds[0], cancelled, log, seeds=[f.seed for f in folds])
            except FOLD_ERRORS as exc:
                # Some seed files can be complete even after a native process failure.
                print(f"Seed group failed: {exc}. Checking completed outputs.", file=log, flush=True)


def resident_folds(worker, groups, log, cancelled, *, acquire=None, released=None, seed_limit=None):
    """Queue one complex ahead. Keep each case locked through validation and atomic publication."""
    try:
        if worker.bundles is None:
            with prepare_weights(worker.model, worker.weights, worker.devices, cancelled):
                worker.load_bundles(log)
    except FOLD_ERRORS as exc:
        for group in groups:
            for fold in group:
                yield fold, "resident", exc
            if released:
                released(group[0])
        return

    active = set()
    waiting = deque()

    def release(locks, fold):
        locks.close()
        active.remove(locks)
        if released:
            released(fold)

    def submit(inputs, result, folds):
        return gpu.submit(copy_context().run, resident_request, worker, inputs, result, folds, cancelled, log)

    def publish(fold, inputs, result, split):
        if split:
            try:
                output = result / str(fold.seed)
                output.mkdir()
                stage_seed_sample(result, output, f"{config.STRUCTURE_STEM}_seed{fold.seed}_sample0")
                publish_prediction(output, fold.target, fold.metadata, fold.sequences)
                return
            except FOLD_ERRORS as exc:
                print(f"Retrying {fold.target} individually: {exc}", file=log, flush=True)
            # Serialize retries with the next queued request. Use a clean directory
            # so no partial sample can fill in for a failed retry.
            result = result / f"retry-{fold.seed}"
            result.mkdir()
            submit(inputs, result, [fold]).result()
        fold.contact_max = publish_prediction(result, fold.target, fold.metadata, fold.sequences)

    def collect():
        folds, inputs, result, future, last = waiting.popleft()
        try:
            future.result()
        except FOLD_ERRORS as exc:
            for fold in folds:
                yield fold, "resident", exc
        else:
            for fold in folds:
                try:
                    publish(fold, inputs, result, len(folds) > 1)
                except FOLD_ERRORS as exc:
                    yield fold, "resident", exc
                else:
                    yield fold, "resident", None
        if last is not None:
            release(last, folds[0])

    gpu = ThreadPoolExecutor(1, thread_name_prefix="localfold-gpu")
    try:
        for group in groups:
            if cancelled.is_set():
                raise KeyboardInterrupt
            locks = ExitStack()
            active.add(locks)
            pending = acquire(group, locks) if acquire else group
            if not pending:
                release(locks, group[0])
                continue
            first = pending[0]
            per_seed = worker.spec.binary == "cf-af2"
            try:
                work = Path(locks.enter_context(TemporaryDirectory(
                    prefix=config.PREDICTION_WORK_PREFIX, dir=first.target.parent)))
                flags = input_flags(work, Path(), first.sequences, first.alignments)
                inputs = None if per_seed else worker.prepare(work, flags, log, first)
            except FOLD_ERRORS as exc:
                for fold in pending:
                    yield fold, "resident", exc
                release(locks, first)
                continue
            # cf-af3 publishes a ranked winner per request. Keep each multi-sample seed's own winner.
            split_seeds = worker.spec.binary == "cf-af3" and worker.spec.inference_defaults["samples"] == 1
            width = (seed_limit or len(pending)) if split_seeds else 1
            for i in range(0, len(pending), width):
                if cancelled.is_set():
                    raise KeyboardInterrupt
                folds = pending[i:i + width]
                result = work / str(i)
                try:
                    if per_seed:
                        inputs = worker.prepare(work, flags, log, folds[0])
                    result.mkdir()
                except FOLD_ERRORS as exc:
                    # Preserve queue order so a failed final seed cannot release
                    # the case while its preceding request is still running.
                    future = Future()
                    future.set_exception(exc)
                else:
                    future = submit(inputs, result, folds)
                waiting.append((folds, inputs, result, future, locks if i + width >= len(pending) else None))
                if len(waiting) == 2:
                    yield from collect()
        while waiting:
            yield from collect()
    finally:
        if active:
            cancelled.set()
        gpu.shutdown(wait=True, cancel_futures=True)
        for locks in active:
            locks.close()


def run_folds(binary, weights, groups, resume, log, cancelled, devices):
    """Report each completed job once and isolate unsupported or failed batch items."""
    pending = {fold.target: fold for group in groups for fold in group}
    if len(pending) > 1:
        try:
            for fold in native_predictions(binary, weights, groups, log, devices=devices, cancelled=cancelled):
                del pending[fold.target]
                yield fold, "native_batch", None
        except FOLD_ERRORS as exc:
            print(f"Native call failed: {exc}. Retrying remaining predictions.", file=log, flush=True)
    for fold in pending.values():
        if cancelled and cancelled.is_set():
            raise KeyboardInterrupt
        try:
            run_model(fold.metadata["model"], binary, fold.sequences, fold.alignments, fold.target,
                      weights, fold.metadata, resume=resume, log=log, devices=devices, cancelled=cancelled)
        except FOLD_ERRORS as exc:
            yield fold, "individual", exc
        else:
            yield fold, "individual", None


def run_model(
    model: str,
    binary: Path,
    chains: tuple[str, ...],
    alignments: list[Path],
    target: Path,
    weights_dir: Path,
    prediction_info: dict,
    resume: bool,
    log=None,
    devices=None,
    cancelled=None,
) -> Path:
    spec = config.MODELS[model]
    if reuse_prediction(target, prediction_info, resume, chains):
        return target

    with TemporaryDirectory(prefix=config.PREDICTION_WORK_PREFIX, dir=target.parent) as temp:
        result = Path(temp) / "result"
        result.mkdir()
        structure_name = f"{config.STRUCTURE_STEM}.{spec.output_format}"
        command = model_command(model, binary, weights_dir, prediction_info["parameters"])
        command.extend(input_flags(Path(temp), Path(), chains, alignments))
        command.append(f"--out=result/{structure_name}")
        print(f"Running {target.name} with {binary} ({spec.version})", file=log, flush=True)
        print(f"Configured weights source: {spec.source}", file=log, flush=True)
        completed = gpu_run(command, devices, cancelled, cwd=temp, stdout=log, stderr=subprocess.STDOUT if log else None)
        if completed.returncode in (-2, 130):
            raise KeyboardInterrupt
        if completed.returncode != 0:
            raise RuntimeError(f"CUDA runner exit code {completed.returncode}")
        publish_prediction(result, target, prediction_info, chains)
        print(f"Saved {target}", file=log, flush=True)
        return target


def main(argv=None) -> int:
    parser = cli.command_parser("infer", "按配对表预测复合物结构，只读取本地比对",
                                usage="%(prog)s -i PAIRS.tsv --model MODEL [MODEL ...] (-o DIR | --result-dir DIR) [选项]")
    cli.add_pair_inputs(parser)
    add_output_arguments(parser, "直接将各个模型的预测写入指定目录")
    cli.add_models(parser, required=True)
    cli.add_seeds(parser)
    cli.add_msa_options(parser, cached_only=True)
    cli.add_crop_options(parser.add_argument_group("末端裁剪"), batch=True)
    parser.add_argument("--msa-cpu", type=cli.positive_int, metavar="N", help="批量裁剪的并发链数")
    cli.add_execution(parser)
    parser.add_argument("--managed-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--report-partial", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--report-events", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_prediction_args(parser, argv)
    jobs = list(predictions(args.model, args.seed))
    try:
        groups = inference_devices(args, {job.model for job in jobs})
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    try:
        table = prediction_rows(args.input)
        if len(table) > 1:
            if args.managed_root is not None:
                raise ValueError("Expected a single pair in a managed inference stage")
            if __package__:
                from .pair_batch import infer_table
            else:
                from pair_batch import infer_table
            args.device_groups = groups
            with result_directory(args.result_dir or args.output) as root:
                if args.input.expanduser().resolve() == root / "pairs.tsv":
                    raise ValueError("Use an output directory separate from the input table")
                return infer_table(root, table, jobs, args)
        args.chains = table[0][1]
    except FOLD_ERRORS as exc:
        parser.exit(1, f"infer: {exc}\n")
    trim = trim_options(args)
    if args.result_dir is not None:
        return run_individual_stage("infer", sys.argv[1:] if argv is None else argv, trim, job_count=len(jobs))
    direct_crop = trim is not None and args.managed_root is None
    try:
        with (
            result_directory(args.output) if direct_crop or args.devices is not None else nullcontext() as root,
            InferenceProgress(len(jobs), disabled=args.report_events or args.managed_root is not None) as progress,
        ):
            if direct_crop:
                register_pair(root, args.chains)
                if code := run_stage("trim", root, trim):
                    return code
                args.managed_root = root
            return infer(args, trim, jobs, groups, progress)
    except FOLD_ERRORS as exc:
        parser.exit(1, f"infer: {exc}\n")


def trimmed_inputs(root, pair, *, emit=print):
    crop = root / config.RESULT_DIRS["trim"]
    manifest_path = crop / config.TRIM_MANIFEST
    manifest = json.loads(manifest_path.read_text())
    if manifest["request"]["inputs"] != pair:
        raise ValueError("Trim result belongs to a different input pair")
    regions = manifest["chains"]
    trim_record = {
        "method": manifest["request"]["method"], "manifest_sha256": file_sha256(manifest_path),
        "original_residues": {role: [regions[role]["start"], regions[role]["end"]] for role in pair},
    }
    chains = (read_chain(crop / "query/trimmed.fa"), read_chain(crop / "target/trimmed.fa"))
    alignments = [crop / role / config.A3M_FILENAME for role in pair]
    emit(f"Trimmed inputs (1-based original residue ranges): {trim_record['original_residues']}")
    return chains, alignments, trim_record


@dataclass
class InferenceInputs:
    output: Path
    identity: dict
    sequences: tuple[str, ...]
    alignments: list[Path]
    digests: list[str]
    trim: dict | None


def inference_inputs(args, trim, jobs):
    """Validate requested inputs against any previous run before planning a single pair."""
    chains = args.chains
    pair = pair_identity(chains)
    output = args.output.resolve()
    if args.managed_root is not None:
        register_pair(args.managed_root, chains)
    trim_record = None
    if trim is not None:
        chains, alignments, trim_record = trimmed_inputs(args.managed_root, pair)
        if args.no_msa:
            alignments = []
    else:
        # Standalone infer reads an existing cache only. Accept both a result
        # directory's infer/ output and a self-contained output with msa/ inside.
        cache_root = output.parent if output.name == config.RESULT_DIRS["infer"] else output
        msa_dir = args.msa_dir or cache_root / config.RESULT_DIRS["msa"]
        alignments = [] if args.no_msa else find_alignments(msa_dir, chains)
    if output.is_dir():
        active = {job.name for job in jobs}
        for record in output.glob(f"*/{config.PREDICTION_FILENAME}"):
            if record.parent.name.startswith(config.PREDICTION_WORK_PREFIX):
                continue
            if args.managed_root is not None and record.parent.name not in active:
                continue
            info = json.loads(record.read_text(encoding="utf-8"))
            previous = info.get("inputs") if isinstance(info, dict) else None
            if not isinstance(previous, dict):
                raise ValueError(f"Invalid input record: {record}")
            changed = [role for role in pair if pair[role] != previous.get(role)]
            if changed:
                raise ValueError(f"Input changed in {output}: {', '.join(changed)}. Choose a new output directory.")
            if info.get("trim") != trim_record:
                raise ValueError(f"Prediction uses a different trimming configuration: {record}. Use a new result directory.")
    digests = {path: file_sha256(path) for path in set(alignments)}
    alignment_digests = [digests[path] for path in alignments]
    output.mkdir(parents=True, exist_ok=True)
    return InferenceInputs(output, pair, chains, alignments, alignment_digests, trim_record)


def plan_inference(args, inputs, jobs, runners, finish):
    """Check cached seeds and determine the backend batch limit for each checkpoint."""
    resume = args.managed_root is not None
    capabilities, plans = {}, []
    for model, group in groupby(jobs, key=lambda job: job.model):
        pending = []
        use_msa = config.MODELS[model].supports_msa
        model_alignments = inputs.alignments if use_msa else []
        model_digests = inputs.digests if use_msa else []
        template = None
        for name, _, seed in group:
            started = time.monotonic()
            try:
                if template is None:
                    runner = resolve_backend(model, args, runners)
                    template = prediction_template(model, runner, args.gpus_per_fold)
                info = prediction_metadata(template, inputs.identity, model_digests, seed)
                console(f"Inference parameters for {name} ({info['checkpoint']}): {json.dumps(info['parameters'])}")
                console(f"Weights directory: {info['weights_dir']}")
                if inputs.trim is not None:
                    info["trim"] = inputs.trim
                target = inputs.output / name
                if reuse_prediction(target, info, resume, inputs.sequences):
                    finish(name, started, reused=True)
                else:
                    pending.append(Fold(inputs.sequences, model_alignments, target, info))
            except FOLD_ERRORS as exc:
                finish(name, started, exc)
        if not pending:
            continue
        limit = min(len(pending), args.seed_batch_size) if args.gpus_per_fold == 1 else 1
        _, size = runner.limits(capabilities, 1, limit)
        plans.append((runner, pending, size))
    return plans


def infer(args, trim, jobs, groups, progress):
    inputs = inference_inputs(args, trim, jobs)
    output = inputs.output
    succeeded = 0
    # A direct 'infer -o' has no parent process to capture native stdout/stderr.
    # Keep backend output off the terminal while rendering the bar.
    terminal_log = None
    if progress.active and args.devices is None and sys.stdout.isatty():
        terminal_log = managed_path(output, config.STAGE_LOG_PATTERN.format(stage="infer"))
        console(f"[infer] Logging to {terminal_log}")
    resume = args.managed_root is not None
    runners = {}
    report_lock = Lock()

    def finish(name, started, error=None, reused=False):
        nonlocal succeeded
        elapsed = round(time.monotonic() - started, 3)
        with report_lock:
            if error is None:
                task_event(args.report_events, name, "ready", inference="reused" if reused else "computed",
                           infer_seconds=elapsed)
                succeeded += 1
            else:
                task_event(args.report_events, name, "failed", reason=str(error), infer_seconds=elapsed)
                console(f"infer: {name}: {error}", file=sys.stderr)
            progress.finish(name, reused=reused, failed=error is not None)

    plans = plan_inference(args, inputs, jobs, runners, finish)
    batches = seed_batches(plans, len(groups))
    residents = {}
    history = load_history(args, groups)
    shapes = {}
    if history:
        for _, chunk in batches:
            plan = [profile_signature(chunk[0].metadata["model"], args, runners, len(chunk))]
            shapes[chunk[0].target] = shape(inputs.sequences, chunk[0].alignments, plan)

    def start(item, devices):
        with report_lock:
            progress.start(item[1][0].target.name)
            for fold in item[1]:
                task_event(args.report_events, fold.target.name, "running")

    def execute(item, devices, cancelled):
        runner, chunk = item
        started = time.monotonic()
        residents[devices] = select_worker(residents.get(devices), runner, devices)
        path = terminal_log if devices is None else managed_path(output, f"gpu-{groups.index(devices)}.log")
        stream = path.open("a", encoding="utf-8", buffering=1) if path else nullcontext(None)
        with stream as log:
            if devices:
                print(f"CUDA_VISIBLE_DEVICES={','.join(devices)} jobs={[f.target.name for f in chunk]}", file=log)

            def run_chunk():
                success = True
                for fold, method, error in dispatch_folds(runner, [chunk], resume, log,
                                                          devices=devices, cancelled=cancelled,
                                                          worker=residents.get(devices)):
                    if error is None and method in ("native_batch", "resident"):
                        print(f"Saved {fold.target}", file=log, flush=True)
                    finish(fold.target.name, started, error)
                    success = success and error is None
                return success

            if history:
                history.measure(devices, [shapes[chunk[0].target]], run_chunk, bool, queue_seconds=started - enqueued)
            else:
                run_chunk()
            if devices:
                print(f"Elapsed: {time.monotonic() - started:.3f}s", file=log)

    def choose(idle, pending):
        return history.choose(idle, [shapes[chunk[0].target] for _, chunk in pending])

    enqueued = time.monotonic()
    try:
        for _ in dispatch(groups, batches, execute, start, choose=choose if history else None):
            pass
    finally:
        for worker in residents.values():
            if worker is not None:
                worker.close()
    if succeeded == len(jobs):
        return 0
    return PARTIAL_INFERENCE if args.report_partial and succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
