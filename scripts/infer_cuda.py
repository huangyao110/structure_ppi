"""Run local CUDA structure inference for one query–target protein pair."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from Bio.PDB import MMCIFIO, PDBParser
from Bio.PDB.PDBExceptions import PDBConstructionException

if __package__:
    from . import config
    from .msa_cache import find_cached_alignments
    from .utils import file_sha256, protein_records
    from .run_report import predictions, task_event
    from .workflow import (PARTIAL_INFERENCE, add_output_arguments, add_seed_argument, add_trim_arguments,
                           pair_identity, register_pair, run_individual_stage, trim_options)
else:
    import config
    from msa_cache import find_cached_alignments
    from utils import file_sha256, protein_records
    from run_report import predictions, task_event
    from workflow import (PARTIAL_INFERENCE, add_output_arguments, add_seed_argument, add_trim_arguments,
                          pair_identity, register_pair, run_individual_stage, trim_options)


CONFIDENCE_NAMES = (config.CONFIDENCE_FILENAME, config.CONFIDENCE_SUMMARY_FILENAME)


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


def prediction_metadata(model, binary, inputs, alignment_digests, weights_dir, seed):
    spec = config.MODELS[model]
    return {
        "model": model, "parameters": {**spec.inference_defaults, "seed": seed}, "inputs": inputs,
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


def publish_prediction(result: Path, target: Path, prediction_info: dict) -> None:
    spec = config.MODELS[prediction_info["model"]]
    structure_name = f"{config.STRUCTURE_STEM}.{spec.output_format}"
    for filename in (structure_name, *CONFIDENCE_NAMES):
        path = result / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"CUDA runner did not write {filename}")
    if spec.output_format == "pdb":
        structure = PDBParser(PERMISSIVE=False, QUIET=True).get_structure(config.STRUCTURE_STEM, result / structure_name)
        if not any(structure.get_atoms()):
            raise RuntimeError("CUDA runner wrote a PDB without atoms")
        writer = MMCIFIO()
        writer.set_structure(structure)
        writer.save(str(result / config.STRUCTURE_CIF))
    (result / config.PREDICTION_FILENAME).write_text(json.dumps(prediction_info, indent=2) + "\n", encoding="utf-8")
    result.rename(target)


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
) -> Path:
    spec = config.MODELS[model]
    if reuse_prediction(target, prediction_info, resume):
        return target

    with TemporaryDirectory(prefix=config.PREDICTION_WORK_PREFIX, dir=target.parent) as temp:
        result = Path(temp) / "result"
        result.mkdir()
        structure_name = f"{config.STRUCTURE_STEM}.{spec.output_format}"
        command = model_command(model, binary, weights_dir, prediction_info["parameters"])
        command.extend([f"--sequence={':'.join(chains)}", f"--out=result/{structure_name}"])
        if alignments:
            if len(alignments) != len(chains):
                raise ValueError("Expected one alignment for each chain")
            names = ["A.a3m", "B.a3m"] if len(chains) == 2 else [f"chain{i}.a3m" for i in range(1, len(chains) + 1)]
            for name, alignment in zip(names, alignments):
                shutil.copyfile(alignment, Path(temp) / name)
            command.append("--a3m=" + ",".join(names))
        print(f"Running {target.name} with {binary} ({spec.version})", flush=True)
        print(f"Configured weights source: {spec.source}", flush=True)
        completed = subprocess.run(command, cwd=temp, stdout=log, stderr=subprocess.STDOUT if log else None)
        if completed.returncode != 0:
            raise RuntimeError(f"CUDA runner exit code {completed.returncode}")
        publish_prediction(result, target, prediction_info)
        print(f"Saved {target}", flush=True)
        return target


def main() -> int:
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
    add_trim_arguments(parser)
    parser.add_argument(
        "--cuda-dir", type=Path, default=os.environ.get(config.CUDA_DIR_ENV),
        help="Directory with the built CUDA executables (or use PATH)",
    )
    parser.add_argument("--weights-dir", type=Path, help="Override the colabfold-cuda weights cache")
    parser.add_argument("--managed-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--report-partial", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--report-events", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    trim = trim_options(args)
    if args.result_dir is not None:
        return run_individual_stage("infer", sys.argv[1:], trim)
    if trim is not None and args.managed_root is None:
        parser.error("Use --result-dir with --trim-disorder so the original inputs and residue mapping are recorded")

    try:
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
        alignment_digests = [file_sha256(path) for path in alignments]
        weights_dir = (args.weights_dir or config.WEIGHTS_DIR).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"infer: {exc}\n")

    jobs = list(predictions(args.model, args.seed))
    succeeded = 0
    for name, model, seed in jobs:
        spec = config.MODELS[model]
        parameters = {**spec.inference_defaults, "seed": seed}
        started = time.monotonic()
        task_event(args.report_events, name, "running")
        print(f"Inference parameters for {name} ({spec.checkpoint}): {json.dumps(parameters)}", flush=True)
        print(f"Weights directory: {weights_dir}", flush=True)
        try:
            binary = find_binary(spec.binary, args.cuda_dir)
            info = prediction_metadata(model, binary, pair, alignment_digests, weights_dir, seed)
            if trim_record is not None:
                info["trim"] = trim_record
            target = output / name
            existed = target.exists()
            run_model(model, binary, chains, alignments, target, weights_dir, info, args.managed_root is not None)
            task_event(args.report_events, name, "ready", inference="reused" if existed else "computed",
                       infer_seconds=round(time.monotonic() - started, 3))
            succeeded += 1
        except (OSError, ValueError, RuntimeError, PDBConstructionException) as exc:
            task_event(args.report_events, name, "failed", reason=str(exc), infer_seconds=round(time.monotonic() - started, 3))
            print(f"infer: {name}: {exc}", file=sys.stderr)
    if succeeded == len(jobs):
        return 0
    return PARTIAL_INFERENCE if args.report_partial and succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
