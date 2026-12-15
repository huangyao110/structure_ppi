"""Predict per-chain intrinsic disorder from cached A3Ms and trim contiguous termini."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from string import ascii_lowercase
from tempfile import TemporaryDirectory

from Bio.SeqIO.FastaIO import SimpleFastaParser

if __package__:
    from . import config
    from .infer_cuda import find_alignments, read_chain
    from .utils import file_sha256
    from .workflow import add_output_arguments, pair_identity, register_pair, run_individual_stage
else:
    import config
    from infer_cuda import find_alignments, read_chain
    from utils import file_sha256
    from workflow import add_output_arguments, pair_identity, register_pair, run_individual_stage


ROLES = ("query", "target")
BINARIES = ("chkparse", "disopred2", "diso_neu_net", "diso_neighb", "combine")
DATA_FILES = ("Nweights.dat", "Mweights.dat", "Cweights.dat", "2weights.dat", "linScale.dat",
              "weights.dat.nmr_nonpdb", "weights_comb.dat", "dso.lst")
STRIP_INSERTIONS = str.maketrans("", "", ascii_lowercase + ".")
ARTIFACTS = ("disorder.diso", "trimmed.fa", config.A3M_FILENAME)


def alignment_rows(path: Path, query: str) -> Iterator[tuple[str, str, str]]:
    with path.open(encoding="utf-8") as handle:
        for index, (header, row) in enumerate(SimpleFastaParser(handle)):
            aligned = row.translate(STRIP_INSERTIONS)
            if index == 0 and row != query:
                raise ValueError(f"A3M master sequence does not match the original query: {path}")
            if not re.fullmatch(r"[A-Za-z.\-]+", row) or len(aligned) != len(query):
                raise ValueError(f"Invalid query-aligned columns in {path}, row {header!r}")
            yield header, row, aligned


def write_profile_alignment(source: Path, sequence: str, dest: Path) -> int:
    seen = set()
    with dest.open("w", encoding="ascii") as handle:
        for _, _, aligned in alignment_rows(source, sequence):
            if aligned in seen or not aligned.strip("-"):
                continue
            # PSI-BLAST needs unique identifiers and equal-width, master-aligned rows.
            handle.write(f">seq{len(seen)}\n{aligned}\n")
            seen.add(aligned)
            if len(seen) >= config.DISOPRED_PROFILE_ROWS:
                break
    if len(seen) < 2:
        raise ValueError(f"{source} needs a homologous row distinct from the query to build a profile")
    return len(seen)


def prepare_checkpoint(path: Path, sequence: str) -> None:
    # chkparse reads NCBIstdaa. BLAST+ can emit the same master as multiline IUPACaa.
    text = path.read_text(encoding="ascii")
    record = re.search(r'\bseq-data\s+iupacaa\s+"([^"]+)"', text)
    if record:
        if "".join(record[1].split()) != sequence:
            raise ValueError("PSI-BLAST checkpoint has an unexpected master sequence")
        alphabet = "-ABCDEFGHIKLMNPQRSTVWXYZU*OJ"
        encoded = bytes(alphabet.index(aa) for aa in sequence).hex().upper()
        path.write_text(text[:record.start()] + f"seq-data ncbistdaa '{encoded}'H" + text[record.end():],
                        encoding="ascii")


def predict(sequence: str, alignment: Path, directory: Path, home: Path, library: Path, psiblast: Path) -> int:
    # DISOPRED2 uses two seven-position terminal windows. The combiner reads four-digit positions.
    if not 14 <= len(sequence) <= 9999:
        raise ValueError(f"DISOPRED3 requires 14–9999 input residues in this adapter, got {len(sequence)}")
    with TemporaryDirectory(dir=directory) as tmp:
        work = Path(tmp)
        count = write_profile_alignment(alignment, sequence, work / "aligned.fa")
        (work / "master.fa").write_text(f">master\n{sequence}\n", encoding="ascii")
        subprocess.run([psiblast, "-in_msa", "aligned.fa", "-subject", "master.fa", "-num_iterations", "1",
                        "-out_pssm", "profile.chk", "-out", "search.txt"], cwd=work, check=True)
        prepare_checkpoint(work / "profile.chk", sequence)
        data = home / "data"
        bins = home / "bin"
        env = {**os.environ, "DSO_LIB_PATH": str(library) + os.sep}
        with (work / "profile.mtx").open("w") as mtx:
            subprocess.run([bins / "chkparse", "profile.chk"], cwd=work, stdout=mtx, check=True)
        with (work / "profile.mtx").open() as mtx:
            if mtx.readline().strip() != str(len(sequence)) or mtx.readline().strip() != sequence:
                raise ValueError("chkparse produced a matrix with an unexpected length or sequence")
        subprocess.run([bins / "disopred2", "chain", "profile.mtx", str(data) + os.sep, str(config.DISOPRED_FPR)],
                       cwd=work, check=True)
        for filename, command in (
            (work / "nn", [bins / "diso_neu_net", data / "weights.dat.nmr_nonpdb", "profile.mtx"]),
            (work / "neighbours", [bins / "diso_neighb", "profile.mtx", data / "dso.lst"]),
            (directory / "disorder.diso", [bins / "combine", data / "weights_comb.dat", "chain.diso", "nn", "neighbours"]),
        ):
            with filename.open("w") as out:
                subprocess.run(command, cwd=work, stdout=out, env=env, check=True)
    return count


def retained_range(prediction: Path, sequence: str) -> tuple[int, int]:
    labels = []
    for line in prediction.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        pos, aa, label, value = line.split()
        index = len(labels)
        if (index >= len(sequence) or int(pos) != index + 1 or aa != sequence[index]
                or label not in ("*", ".") or not 0 <= float(value) <= 1):
            raise ValueError(f"Invalid DISOPRED output at residue {index + 1}: {prediction}")
        labels.append(label)
    if len(labels) != len(sequence):
        raise ValueError(f"Incomplete DISOPRED output: expected {len(sequence)} residues, got {len(labels)}")
    if "." not in labels:
        raise ValueError("DISOPRED classified the entire chain as disordered; cannot dock an empty chain")
    return labels.index(".") + 1, len(labels) - labels[::-1].index(".")


def crop_alignment(source: Path, dest: Path, sequence: str, start: int, end: int) -> None:
    with dest.open("w", encoding="utf-8") as out:
        for header, row, aligned in alignment_rows(source, sequence):
            if not aligned[start - 1:end].strip("-"):
                continue
            columns = [m.start() for m in re.finditer(r"[A-Z-]", row)]
            left = 0 if start == 1 else columns[start - 1]
            right = len(row) if end == len(sequence) else columns[end - 1] + 1
            out.write(f">{header}\n{row[left:right]}\n")


def library_fingerprint(library: Path, listing: Path) -> str:
    digest = hashlib.sha256()
    for name in listing.read_text().split():
        if not name.startswith("#"):
            entry = (library / f"{name}.dso").stat()
            digest.update(f"{name} {entry.st_size} {entry.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def trim_pair(chains: tuple[str, str], alignments: list[Path], output: Path, installation: Path | None) -> None:
    installation = installation or os.environ.get(config.DISOPRED_HOME_ENV)
    if not installation:
        raise ValueError("Set DISOPRED_HOME or use --disopred-dir with a DISOPRED3 installation")
    home = Path(installation).expanduser().resolve()
    library = Path(os.environ.get("DSO_LIB_PATH") or home / "dso_lib").expanduser().resolve()
    if not library.is_dir():
        raise FileNotFoundError(f"DISOPRED3 reference library missing: {library} (set DSO_LIB_PATH)")
    executable = shutil.which("psiblast")
    if not executable:
        raise FileNotFoundError("psiblast executable missing; install NCBI BLAST+ in the active environment")
    psiblast = Path(executable).resolve()
    programs = [home / "bin" / name for name in BINARIES] + [psiblast]
    for program in programs:
        if not program.is_file() or not os.access(program, os.X_OK):
            raise FileNotFoundError(f"Cannot execute {program}")
    source_digests = {role: file_sha256(path) for role, path in zip(ROLES, alignments)}
    request = {
        "method": "DISOPRED3-from-A3M", "policy": "continuous-termini-v1", "disopred2_fpr": config.DISOPRED_FPR,
        "max_profile_rows": config.DISOPRED_PROFILE_ROWS,
        "inputs": pair_identity(chains), "source_a3m": source_digests,
        "installation": str(home), "library": str(library),
        "library_fingerprint": library_fingerprint(library, home / "data/dso.lst"),
        "programs": {str(path): path.stat().st_mtime_ns for path in programs},
        "data": {name: file_sha256(home / "data" / name) for name in DATA_FILES},
    }
    if output.exists():
        manifest = json.loads((output / config.TRIM_MANIFEST).read_text())
        if manifest.get("request") != request:
            raise ValueError(f"Trim inputs or installation changed in {output}. Use a new result directory.")
        for role, chain in zip(ROLES, chains):
            region = manifest["chains"][role]
            for name in ARTIFACTS:
                if file_sha256(output / role / name) != region["files"][name]:
                    raise ValueError(f"Changed trim output: {output / role / name}")
            start, end = retained_range(output / role / "disorder.diso", chain)
            if (region["start"], region["end"], region["original_length"]) != (start, end, len(chain)):
                raise ValueError(f"Changed original residue range for {role} in {output / config.TRIM_MANIFEST}")
        print(f"Reused DISOPRED3 results: {output}", flush=True)
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".trim-", dir=output.parent) as tmp:
        staged = Path(tmp) / "trim"
        staged.mkdir()
        regions = {}
        for role, chain, alignment in zip(ROLES, chains, alignments):
            directory = staged / role
            directory.mkdir()
            try:
                if role == "target" and (chain, alignment) == (chains[0], alignments[0]):
                    shutil.copyfile(staged / "query/disorder.diso", directory / "disorder.diso")
                    rows = regions["query"]["profile_rows"]
                else:
                    rows = predict(chain, alignment, directory, home, library, psiblast)
                start, end = retained_range(directory / "disorder.diso", chain)
                (directory / "trimmed.fa").write_text(f">{role}\n{chain[start - 1:end]}\n", encoding="ascii")
                crop_alignment(alignment, directory / config.A3M_FILENAME, chain, start, end)
                if file_sha256(alignment) != source_digests[role]:
                    raise ValueError(f"MSA changed during trimming: {alignment}. Retry the stage.")
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                raise ValueError(f"{role}: {exc}") from exc
            regions[role] = {"start": start, "end": end, "original_length": len(chain), "profile_rows": rows,
                             "files": {name: file_sha256(directory / name) for name in ARTIFACTS}}
            print(f"{role}: {rows} MSA rows, retained original residues {start}–{end} of {len(chain)}", flush=True)
        (staged / config.TRIM_MANIFEST).write_text(json.dumps({"request": request, "chains": regions}, indent=2) + "\n")
        staged.rename(output)
    print(f"Wrote trimmed chains and alignments to {output}", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="structppi trim", description=__doc__)
    parser.add_argument("-q", "--query", type=Path, required=True)
    parser.add_argument("-t", "--target", type=Path, required=True)
    parser.add_argument("--msa-dir", type=Path)
    parser.add_argument("--disopred-dir", type=Path, help="DISOPRED installation (default: DISOPRED_HOME)")
    add_output_arguments(parser, "New directory for both trimmed chains and residue ranges")
    parser.add_argument("--managed-root", type=Path, help=argparse.SUPPRESS)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if args.result_dir is not None:
        return run_individual_stage("trim", argv)
    if args.msa_dir is None:
        parser.error("--msa-dir is required with --output")
    try:
        chains = (read_chain(args.query), read_chain(args.target))
        if args.managed_root is not None:
            register_pair(args.managed_root, chains)
        trim_pair(chains, find_alignments(args.msa_dir, chains), args.output.resolve(), args.disopred_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"trim: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
