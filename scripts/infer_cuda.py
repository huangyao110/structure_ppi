"""Run local CUDA structure inference for one query–target protein pair."""

import argparse
import fcntl
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from contextlib import ExitStack, contextmanager, nullcontext
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock

if __package__:
    from . import config
    from .gpu_profile import shape
    from .gpu_schedule import add_gpu_arguments, device_groups, dispatch, gpu_run, load_history
    from .msa_cache import find_cached_alignments
    from .utils import file_sha256, protein_records
    from .run_report import predictions, task_event
    from .workflow import (PARTIAL_INFERENCE, add_output_arguments, add_seed_argument, add_seed_batch_size, add_trim_arguments,
                           managed_path, pair_identity, register_pair, result_directory, run_individual_stage, trim_options)
else:
    import config
    from gpu_profile import shape
    from gpu_schedule import add_gpu_arguments, device_groups, dispatch, gpu_run, load_history
    from msa_cache import find_cached_alignments
    from utils import file_sha256, protein_records
    from run_report import predictions, task_event
    from workflow import (PARTIAL_INFERENCE, add_output_arguments, add_seed_argument, add_seed_batch_size, add_trim_arguments,
                          managed_path, pair_identity, register_pair, result_directory, run_individual_stage, trim_options)


CONFIDENCE_NAMES = (config.CONFIDENCE_FILENAME, config.CONFIDENCE_SUMMARY_FILENAME)
FOLD_ERRORS = (OSError, ValueError, RuntimeError)


@dataclass
class Fold:
    sequences: tuple[str, ...]
    alignments: list[Path]
    target: Path
    metadata: dict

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


def seed_group_size(model, help_text, limit):
    spec = config.MODELS[model]
    if spec.binary == "cf-af3" and "--seeds=" in help_text and spec.inference_defaults.get("samples") == 1:
        return limit
    if spec.binary == "cf-ef2" and "--seed=" in help_text.partition("--batch=")[2]:
        return limit
    return 1


def seed_batches(plans, lanes):
    if lanes == 1:
        return [(binary, folds[i:i + limit]) for binary, folds, limit in plans
                for i in range(0, len(folds), limit)]
    counts = [math.ceil(len(folds) / limit) for _, folds, limit in plans]
    # Add native calls only to use otherwise idle GPUs. Balance both the short
    # last batch and the splits, e.g. eight seeds on three cards run as 3/3/2.
    while plans and sum(counts) < lanes:
        i = max(range(len(plans)), key=lambda j: len(plans[j][1]) / counts[j])
        if counts[i] == len(plans[i][1]):
            break
        counts[i] += 1
    batches = []
    for (binary, folds, _), count in zip(plans, counts):
        for i in range(count):
            batches.append((binary, folds[i * len(folds) // count:(i + 1) * len(folds) // count]))
    return sorted(batches, key=lambda item: len(item[1]), reverse=True)


def read_chain(path: Path) -> str:
    records = protein_records(path)
    if len(records) != 1:
        raise ValueError(f"{path} must contain exactly one FASTA sequence")
    return records[0][1]


def find_alignments(msa_dir: Path, chains: tuple[str, str]) -> list[Path]:
    if not msa_dir.is_dir():
        raise FileNotFoundError(f"MSA directory not found: {msa_dir}")
    cached = find_cached_alignments(msa_dir, chains)
    alignments = []
    for role, sequence in zip(("query (chain A)", "target (chain B)"), chains):
        if sequence not in cached:
            raise FileNotFoundError(f"No {config.A3M_FILENAME} matching {role} in {msa_dir}; run msa or provide --msa-dir")
        alignments.append(cached[sequence])
    return alignments


def find_binary(name: str, checkout: Path | None) -> Path:
    candidate = checkout.expanduser().resolve() / name if checkout is not None else name
    binary = shutil.which(candidate)
    if binary is None:
        raise FileNotFoundError(f"Cannot execute {candidate}; provide a built colabfold-cuda checkout with --cuda-dir")
    return Path(binary).resolve()


def complete_prediction(result: Path) -> bool:
    files = [result / name for name in (config.STRUCTURE_CIF, *CONFIDENCE_NAMES)]
    return not result.is_symlink() and all(path.is_file() and path.stat().st_size > 0 for path in files)


def prediction_metadata(model, binary, inputs, alignment_digests, weights_dir, seed, gpu_count=1):
    spec = config.MODELS[model]
    parameters = {**spec.inference_defaults, "seed": seed}
    if gpu_count > 1:
        parameters["gpus"] = gpu_count
    return {
        "model": model, "parameters": parameters, "inputs": inputs,
        "alignments": alignment_digests, "checkpoint": spec.checkpoint, "binary": str(binary),
        "binary_mtime_ns": binary.stat().st_mtime_ns, "weights_dir": str(weights_dir),
    }


def reuse_prediction(target: Path, prediction_info: dict, resume: bool) -> bool:
    if target.exists() or target.is_symlink():
        info_file = target / config.PREDICTION_FILENAME
        if resume and complete_prediction(target) and info_file.is_file():
            previous = json.loads(info_file.read_text(encoding="utf-8"))
            if previous == prediction_info:
                print(f"Reused {target.name}: {target}", flush=True)
                return True
            if "parameters" not in previous:
                raise FileExistsError(f"Legacy prediction has no recorded parameters: {target}. "
                                      "Use --seed N for a separate prediction or choose a new --result-dir.")
        raise FileExistsError(f"Model output already exists without a matching completed prediction: {target}. "
                              "Use a new --result-dir for this model.")
    return False


def model_command(model, binary, weights_dir, parameters):
    spec = config.MODELS[model]
    options = parameters.copy()
    if spec.binary == "cf-af3":
        # The fold's seed is separate from the featuriser's conformer seed.
        options["seeds"] = options.pop("seed")
    return [str(binary), f"--model={spec.checkpoint}", f"--weights-dir={weights_dir}",
            *(f"--{key}={value}" for key, value in options.items())]


def read_pdb(path):
    from Bio.PDB import PDBParser
    from Bio.PDB.PDBExceptions import PDBConstructionException

    try:
        return PDBParser(PERMISSIVE=False, QUIET=True).get_structure(config.STRUCTURE_STEM, path)
    except PDBConstructionException as exc:
        raise ValueError(f"Invalid PDB: {exc}") from exc


def publish_prediction(result: Path, target: Path, prediction_info: dict) -> None:
    spec = config.MODELS[prediction_info["model"]]
    structure_name = f"{config.STRUCTURE_STEM}.{spec.output_format}"
    for filename in (structure_name, *CONFIDENCE_NAMES):
        path = result / filename
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"CUDA runner did not write {filename}")
    if spec.output_format == "pdb":
        from Bio.PDB import MMCIFIO

        structure = read_pdb(result / structure_name)
        if not any(structure.get_atoms()):
            raise RuntimeError("CUDA runner wrote a PDB without atoms")
        writer = MMCIFIO()
        writer.set_structure(structure)
        writer.save(str(result / config.STRUCTURE_CIF))
    (result / config.PREDICTION_FILENAME).write_text(json.dumps(prediction_info, indent=2) + "\n", encoding="utf-8")
    result.rename(target)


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


def validate_recovery(directory, fold):
    """A failed process can leave truncated files. Require matching chains and complete confidence data."""
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    from Bio.SeqUtils import seq1

    spec = config.MODELS[fold.metadata["model"]]
    structure = directory / f"{config.STRUCTURE_STEM}.{spec.output_format}"
    try:
        if spec.output_format == "cif":
            table = MMCIF2Dict(str(structure))
            fields = ("label_asym_id", "label_atom_id", "label_comp_id", "Cartn_x", "Cartn_y", "Cartn_z")
            atoms = zip(*(table["_atom_site." + key] for key in fields), strict=True)
        else:
            pdb = read_pdb(structure)
            atoms = ((chain.id, atom.name, residue.resname, *atom.coord)
                     for chain in pdb.get_chains() for residue in chain for atom in residue)
        sequences = {}
        atom_count = 0
        for chain, name, residue, x, y, z in atoms:
            atom_count += 1
            if not all(math.isfinite(float(v)) for v in (x, y, z)):
                raise ValueError("nonfinite coordinates")
            if name == "CA":
                sequences.setdefault(chain, []).append(seq1(residue))
        if tuple("".join(seq) for seq in sequences.values()) != fold.sequences:
            raise ValueError("incomplete or mismatched chains")
        summary = json.loads((directory / config.CONFIDENCE_SUMMARY_FILENAME).read_text())
        metrics = [summary[k] for k in ("iptm", "ptm") if isinstance(summary, dict) and summary.get(k) is not None]
        if not metrics or not all(map(math.isfinite, metrics)):
            raise ValueError("missing or nonfinite confidence summary")
        n = sum(map(len, fold.sequences))
        confidence = json.loads((directory / config.CONFIDENCE_FILENAME).read_text())
        pae = confidence["pae"]
        if len(pae) != n or any(len(r) != n or not all(map(math.isfinite, r)) for r in pae):
            raise ValueError("invalid PAE matrix")
        if confidence.get("atom_plddts") is not None:
            plddt, size = confidence["atom_plddts"], atom_count
        else:
            plddt, size = confidence["token_plddts"], n
        if len(plddt) != size or not all(map(math.isfinite, plddt)):
            raise ValueError("invalid pLDDT values")
    except (KeyError, TypeError, IndexError, StopIteration, OverflowError) as exc:
        raise ValueError(f"Invalid partial output: {exc}") from exc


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
                if proc.returncode:
                    validate_recovery(result, fold)
                publish_prediction(result, fold.target, fold.metadata)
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
    with (weights / f".structppi-{model}.lock").open("a") as lock:
        while not all(marker.is_file() for marker in markers):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if cancelled.wait(0.2):
                    raise KeyboardInterrupt
        yield


def dispatch_folds(binary, weights, groups, resume, log=None, *, cancelled=None, devices=None):
    cancelled = cancelled or Event()
    with ExitStack() as locks:
        try:
            locks.enter_context(prepare_weights(groups[0][0].metadata["model"], weights, devices, cancelled))
        except FOLD_ERRORS as exc:
            for group in groups:
                for fold in group:
                    yield fold, "individual", exc
            return
        yield from run_folds(binary, weights, groups, resume, log, cancelled, devices)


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
    if reuse_prediction(target, prediction_info, resume):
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
        publish_prediction(result, target, prediction_info)
        print(f"Saved {target}", file=log, flush=True)
        return target


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="main.py infer", description=__doc__)
    parser.add_argument("-q", "--query", type=Path, required=True, help="FASTA containing one protein chain")
    parser.add_argument("-t", "--target", type=Path, required=True, help="FASTA containing one protein chain")
    parser.add_argument("-a3m", "--msa-dir", type=Path, help=f"Reuse the local {config.A3M_FILENAME} cache for both chains")
    add_output_arguments(parser, "Write model directories directly into this directory")
    parser.add_argument(
        "--model", choices=(*config.MODELS, "all"), action="append", required=True,
        help="Choose a model, repeat the flag, or use all",
    )
    add_seed_argument(parser)
    add_seed_batch_size(parser)
    add_gpu_arguments(parser)
    add_trim_arguments(parser)
    parser.add_argument(
        "--cuda-dir", type=Path, default=os.environ.get(config.CUDA_DIR_ENV),
        help="Directory with the built CUDA executables (or use PATH)",
    )
    parser.add_argument("--weights-dir", type=Path, help="Override the colabfold-cuda weights cache")
    parser.add_argument("--managed-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--report-partial", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--report-events", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    jobs = list(predictions(args.model, args.seed))
    try:
        groups = device_groups(args, {job.model for job in jobs})
        if args.gpus_per_fold > 1:
            check_sharded_backends({job.model for job in jobs}, args.cuda_dir)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    trim = trim_options(args)
    if args.result_dir is not None:
        return run_individual_stage("infer", sys.argv[1:] if argv is None else argv, trim)
    if trim is not None and args.managed_root is None:
        parser.error("Use --result-dir with --trim-disorder so the original inputs and residue mapping are recorded")
    try:
        with result_directory(args.output) if args.devices is not None else nullcontext():
            return infer(args, trim, jobs, groups)
    except FOLD_ERRORS as exc:
        parser.exit(1, f"infer: {exc}\n")


def infer(args, trim, jobs, groups):
    chains = (read_chain(args.query), read_chain(args.target))
    pair = pair_identity(chains)
    output = args.output.resolve()
    if args.managed_root is not None:
        register_pair(args.managed_root, chains)
    trim_record = None
    if trim is not None:
        crop = args.managed_root / config.RESULT_DIRS["trim"]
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
        print(f"Trimmed inputs (1-based original residue ranges): {trim_record['original_residues']}", flush=True)
    else:
        alignments = find_alignments(args.msa_dir, chains) if args.msa_dir is not None else []
    if output.is_dir():
        for record in output.glob(f"*/{config.PREDICTION_FILENAME}"):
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
    weights_dir = (args.weights_dir or config.WEIGHTS_DIR).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    succeeded = 0
    resume = args.managed_root is not None
    capabilities = {}
    plans = []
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
                print(f"infer: {name}: {error}", file=sys.stderr)

    for model, group in groupby(jobs, key=lambda job: job.model):
        spec = config.MODELS[model]
        pending = []
        for name, _, seed in group:
            started = time.monotonic()
            parameters = {**spec.inference_defaults, "seed": seed}
            print(f"Inference parameters for {name} ({spec.checkpoint}): {json.dumps(parameters)}", flush=True)
            print(f"Weights directory: {weights_dir}", flush=True)
            try:
                binary = find_binary(spec.binary, args.cuda_dir)
                info = prediction_metadata(model, binary, pair, alignment_digests, weights_dir, seed, args.gpus_per_fold)
                if trim_record is not None:
                    info["trim"] = trim_record
                target = output / name
                if reuse_prediction(target, info, resume):
                    finish(name, started, reused=True)
                else:
                    pending.append(Fold(chains, alignments, target, info))
            except FOLD_ERRORS as exc:
                finish(name, started, exc)
        if not pending:
            continue
        if (len(pending) > 1 and args.gpus_per_fold == 1 and args.seed_batch_size > 1 and
                spec.binary != "cf-af2" and binary not in capabilities):
            capabilities[binary] = backend_help(binary)
        size = seed_group_size(model, capabilities.get(binary, ""), args.seed_batch_size)
        if args.gpus_per_fold > 1:
            size = 1
        plans.append((binary, pending, size))

    batches = seed_batches(plans, len(groups))
    history = load_history(args, groups)
    shapes = {}
    if history:
        for binary, chunk in batches:
            info = chunk[0].metadata
            params = {k: v for k, v in info["parameters"].items() if k != "seed"}
            plan = [(info["checkpoint"], info["binary_mtime_ns"], params, len(chunk))]
            shapes[chunk[0].target] = shape(chains, alignments, plan)

    def start(item, devices):
        with report_lock:
            for fold in item[1]:
                task_event(args.report_events, fold.target.name, "running")

    def execute(item, devices, cancelled):
        binary, chunk = item
        started = time.monotonic()
        stream = nullcontext(None) if devices is None else managed_path(
            output, f"gpu-{groups.index(devices)}.log").open("a", encoding="utf-8", buffering=1)
        with stream as log:
            if devices:
                print(f"CUDA_VISIBLE_DEVICES={','.join(devices)} jobs={[f.target.name for f in chunk]}", file=log)

            def run_chunk():
                success = True
                for fold, method, error in dispatch_folds(binary, weights_dir, [chunk], resume, log,
                                                          devices=devices, cancelled=cancelled):
                    if method == "native_batch":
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
    for _ in dispatch(groups, batches, execute, start, choose=choose if history else None):
        pass
    if succeeded == len(jobs):
        return 0
    return PARTIAL_INFERENCE if args.report_partial and succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
