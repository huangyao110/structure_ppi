"""Run local CUDA structure inference for one query–target protein pair."""

import argparse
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
    from .to_proteinx_input import collect_a3m_mappings
    from .utils import md5_str
else:
    from to_proteinx_input import collect_a3m_mappings
    from utils import md5_str


MODELS = {
    "opendde-v2": ("cf-af3", "opendde_v2"),
    "mol-1": ("cf-af3", "mol1"),
    "af2": ("cf-af2", "model_1_multimer_v3"),
    "esmfold2": ("cf-ef2", "ef2"),
    "boltz-2": ("cf-af3", "boltz2"),
}
CONFIDENCE_NAMES = ("fold_confidences.json", "fold_summary_confidences.json")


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


def run_model(
    model: str,
    binary: Path,
    chains: tuple[str, str],
    alignments: list[Path],
    output: Path,
    weights_dir: Path | None,
) -> Path:
    target = output / model
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Model output already exists: {target}")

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
        return result.rename(target)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-q", "--query", type=Path, required=True, help="FASTA containing one protein chain")
    parser.add_argument("-t", "--target", type=Path, required=True, help="FASTA containing one protein chain")
    parser.add_argument("-a3m", "--msa-dir", type=Path, help="Reuse the local 0.a3m cache for both chains")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output directory for this protein pair")
    parser.add_argument(
        "--model", choices=(*MODELS, "all"), action="append", required=True,
        help="Choose a model, repeat the flag, or use all",
    )
    parser.add_argument(
        "--cuda-dir", type=Path, default=os.environ.get("COLABFOLD_CUDA_DIR"),
        help="Directory with the built CUDA executables (or use PATH)",
    )
    parser.add_argument("--weights-dir", type=Path, help="Override the colabfold-cuda weights cache")
    args = parser.parse_args()

    try:
        chains = (read_chain(args.query), read_chain(args.target))
        alignments = find_alignments(args.msa_dir, chains) if args.msa_dir is not None else []
        weights_dir = args.weights_dir.expanduser().resolve() if args.weights_dir is not None else None
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"infer: {exc}\n")

    models = tuple(MODELS) if "all" in args.model else dict.fromkeys(args.model)
    failed = False
    for model in models:
        try:
            binary = find_binary(MODELS[model][0], args.cuda_dir)
            result = run_model(model, binary, chains, alignments, output, weights_dir)
            print(f"Saved {result}")
        except (OSError, ValueError, RuntimeError, PDBConstructionException) as exc:
            print(f"infer: {model}: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
