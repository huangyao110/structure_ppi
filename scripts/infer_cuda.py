"""Run local CUDA structure inference for one query–target protein pair."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from Bio import SeqIO
from Bio.PDB import MMCIFIO, PDBParser
from Bio.PDB.PDBExceptions import PDBConstructionException

if __package__:
    from .environment import MODELS
    from .to_proteinx_input import collect_a3m_mappings
    from .utils import file_sha256, md5_str
    from .workflow import PARTIAL_INFERENCE, add_output_arguments, pair_identity, register_pair, run_individual_stage
else:
    from environment import MODELS
    from to_proteinx_input import collect_a3m_mappings
    from utils import file_sha256, md5_str
    from workflow import PARTIAL_INFERENCE, add_output_arguments, pair_identity, register_pair, run_individual_stage


CONFIDENCE_NAMES = ("fold_confidences.json", "fold_summary_confidences.json")
PREDICTION_INFO = "prediction.json"


def read_chain(path: Path) -> str:
    try:
        sequence = str(SeqIO.read(path, "fasta").seq).upper()
    except ValueError as exc:
        raise ValueError(f"{path} must contain exactly one FASTA sequence ({exc})") from exc
    if not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWYX]+", sequence):
        raise ValueError(f"{path} must contain an ungapped protein sequence (standard residues or X)")
    return sequence


def find_alignments(msa_dir: Path, chains: tuple[str, str]) -> list[Path]:
    if not msa_dir.is_dir():
        raise FileNotFoundError(f"MSA directory not found: {msa_dir}")
    by_hash = collect_a3m_mappings(msa_dir)
    alignments = []
    for chain_id, sequence in zip("AB", chains):
        folder = by_hash.get(md5_str(sequence))
        alignment = folder / "0.a3m" if folder is not None else None
        if alignment is None or not alignment.is_file():
            raise FileNotFoundError(f"No 0.a3m for chain {chain_id} in {msa_dir}")
        with alignment.open() as handle:
            query = next(SeqIO.parse(handle, "fasta"), None)
        if query is None or str(query.seq).upper() != sequence:
            raise ValueError(f"The first A3M sequence must match chain {chain_id}: {alignment}")
        alignments.append(alignment)
    return alignments


def find_binary(name: str, checkout: Path | None) -> Path:
    candidate = checkout.expanduser().resolve() / name if checkout is not None else name
    binary = shutil.which(candidate)
    if binary is None:
        raise FileNotFoundError(f"Cannot execute {candidate}; provide a built colabfold-cuda checkout with --cuda-dir")
    return Path(binary).resolve()


def complete_prediction(result: Path) -> bool:
    files = [result / name for name in ("fold.cif", *CONFIDENCE_NAMES)]
    return not result.is_symlink() and all(path.is_file() and path.stat().st_size > 0 for path in files)


def run_model(
    model: str,
    binary: Path,
    chains: tuple[str, str],
    alignments: list[Path],
    output: Path,
    weights_dir: Path | None,
    prediction_info: dict,
    resume: bool,
) -> Path:
    target = output / model
    if target.exists() or target.is_symlink():
        info_file = target / PREDICTION_INFO
        if resume and complete_prediction(target) and info_file.is_file():
            if json.loads(info_file.read_text(encoding="utf-8")) == prediction_info:
                print(f"Reused {model}: {target}", flush=True)
                return target
        raise FileExistsError(f"Model output already exists without a matching completed prediction: {target}. "
                              "Use a new --result-dir for this model.")

    with TemporaryDirectory(prefix=".colabfold-", dir=output) as temp:
        result = Path(temp) / "result"
        result.mkdir()
        binary_name, checkpoint = MODELS[model]
        structure_name = "fold.cif" if binary_name == "cf-af3" else "fold.pdb"
        command = [
            str(binary), f"--model={checkpoint}",
            f"--sequence={':'.join(chains)}", f"--out=result/{structure_name}",
        ]
        if alignments:
            for name, alignment in zip(("A.a3m", "B.a3m"), alignments):
                shutil.copyfile(alignment, Path(temp) / name)
            command.append("--a3m=A.a3m,B.a3m")
        if weights_dir is not None:
            command.append(f"--weights-dir={weights_dir}")

        print(f"Running {model} with {binary.name}", flush=True)
        completed = subprocess.run(command, cwd=temp)
        if completed.returncode != 0:
            raise RuntimeError(f"CUDA runner exit code {completed.returncode}")
        for filename in (structure_name, *CONFIDENCE_NAMES):
            path = result / filename
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"CUDA runner did not write {filename}")
        if structure_name == "fold.pdb":
            structure = PDBParser(PERMISSIVE=False, QUIET=True).get_structure("fold", result / structure_name)
            if not any(structure.get_atoms()):
                raise RuntimeError("CUDA runner wrote a PDB without atoms")
            writer = MMCIFIO()
            writer.set_structure(structure)
            writer.save(str(result / "fold.cif"))
        (result / PREDICTION_INFO).write_text(json.dumps(prediction_info, indent=2) + "\n", encoding="utf-8")
        result.rename(target)
        print(f"Saved {target}", flush=True)
        return target


def main() -> int:
    parser = argparse.ArgumentParser(prog="main.py infer", description=__doc__)
    parser.add_argument("-q", "--query", type=Path, required=True, help="FASTA containing one protein chain")
    parser.add_argument("-t", "--target", type=Path, required=True, help="FASTA containing one protein chain")
    parser.add_argument("-a3m", "--msa-dir", type=Path, help="Reuse the local 0.a3m cache for both chains")
    add_output_arguments(parser, "Write model directories directly into this directory")
    parser.add_argument(
        "--model", choices=(*MODELS, "all"), action="append", required=True,
        help="Choose a model, repeat the flag, or use all",
    )
    parser.add_argument(
        "--cuda-dir", type=Path, default=os.environ.get("COLABFOLD_CUDA_DIR"),
        help="Directory with the built CUDA executables (or use PATH)",
    )
    parser.add_argument("--weights-dir", type=Path, help="Override the colabfold-cuda weights cache")
    parser.add_argument("--managed", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--report-partial", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.result_dir is not None:
        return run_individual_stage("infer", sys.argv[1:])

    try:
        chains = (read_chain(args.query), read_chain(args.target))
        pair = pair_identity(chains)
        output = args.output.resolve()
        if args.managed:
            register_pair(output.parent, chains)
        if output.is_dir():
            for record in output.glob(f"*/{PREDICTION_INFO}"):
                info = json.loads(record.read_text(encoding="utf-8"))
                previous = info.get("inputs") if isinstance(info, dict) else None
                if not isinstance(previous, dict):
                    raise ValueError(f"Invalid input record: {record}")
                changed = [role for role in pair if pair[role] != previous.get(role)]
                if changed:
                    raise ValueError(f"Input changed in {output}: {', '.join(changed)}. Choose a new output directory.")
        alignments = find_alignments(args.msa_dir, chains) if args.msa_dir is not None else []
        alignment_digests = [file_sha256(path) for path in alignments]
        weights_dir = args.weights_dir.expanduser().resolve() if args.weights_dir is not None else None
        output.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"infer: {exc}\n")

    models = tuple(MODELS) if "all" in args.model else dict.fromkeys(args.model)
    succeeded = 0
    for model in models:
        try:
            binary = find_binary(MODELS[model][0], args.cuda_dir)
            info = {
                "inputs": pair,
                "alignments": alignment_digests,
                "checkpoint": MODELS[model][1],
                "binary": str(binary),
                "binary_mtime_ns": binary.stat().st_mtime_ns,
                "weights_dir": str(weights_dir or Path.home() / ".cache/localfold"),
            }
            run_model(model, binary, chains, alignments, output, weights_dir, info, args.managed)
            succeeded += 1
        except (OSError, ValueError, RuntimeError, PDBConstructionException) as exc:
            print(f"infer: {model}: {exc}", file=sys.stderr)
    if succeeded == len(models):
        return 0
    return PARTIAL_INFERENCE if args.report_partial and succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
