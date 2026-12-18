"""Predict per-chain intrinsic disorder from cached A3Ms and trim contiguous termini."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from string import ascii_lowercase
from tempfile import TemporaryDirectory
from threading import Lock

if __package__:
    from . import cli_options as cli, config, crop_cache, crop_tools, environment
    from .infer_cuda import find_alignments
    from .pair_inputs import prediction_rows
    from .utils import fasta_entries, file_sha256, sha256_str
    from .workflow import add_output_arguments, pair_identity, register_pair, run_individual_stage
else:
    import cli_options as cli
    import config
    import crop_cache
    import crop_tools
    import environment
    from infer_cuda import find_alignments
    from pair_inputs import prediction_rows
    from utils import fasta_entries, file_sha256, sha256_str
    from workflow import add_output_arguments, pair_identity, register_pair, run_individual_stage


ROLES = ("query", "target")
STRIP_INSERTIONS = str.maketrans("", "", ascii_lowercase + ".")
ARTIFACTS = ("disorder.diso", "trimmed.fa", config.A3M_FILENAME)


def crop_workers(requested, count):
    """Leave room for scoring and inference while bounding concurrent DISOPRED processes."""
    if requested is None:
        cpus = crop_tools.available_cpus()
        requested = min(cpus, 16, max(4, cpus * 3 // 4))
    return max(1, min(requested, count))


def crop_settings():
    return {"method": "DISOPRED3-from-A3M", "policy": "continuous-termini-v1",
            "disopred2_fpr": config.DISOPRED_FPR, "max_profile_rows": config.DISOPRED_PROFILE_ROWS}


def alignment_rows(path: Path, query: str) -> Iterator[tuple[str, str, str]]:
    with path.open(encoding="utf-8") as handle:
        for index, (header, row) in enumerate(fasta_entries(handle, a3m=True, full_header=True)):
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


def predict(sequence: str, alignment: Path, directory: Path, tools: crop_tools.CropTools) -> int:
    with TemporaryDirectory(dir=directory) as tmp, (directory / "tools.log").open("w") as log:
        work = Path(tmp)
        run = partial(subprocess.run, cwd=work, check=True, stderr=log)
        count = write_profile_alignment(alignment, sequence, work / "aligned.fa")
        (work / "master.fa").write_text(f">master\n{sequence}\n", encoding="ascii")
        run([tools.psiblast, "-in_msa", "aligned.fa", "-subject", "master.fa", "-num_iterations", "1",
             "-out_pssm", "profile.chk", "-out", "search.txt"], env={**os.environ, "BLAST_USAGE_REPORT": "false"})
        prepare_checkpoint(work / "profile.chk", sequence)
        data = tools.home / "data"
        bins = tools.home / "bin"
        env = {**os.environ, "DSO_LIB_PATH": str(tools.library) + os.sep}
        with (work / "profile.mtx").open("w") as mtx:
            run([bins / "chkparse", "profile.chk"], stdout=mtx)
        with (work / "profile.mtx").open() as mtx:
            if mtx.readline().strip() != str(len(sequence)) or mtx.readline().strip() != sequence:
                raise ValueError("chkparse produced a matrix with an unexpected length or sequence")
        run([bins / "disopred2", "chain", "profile.mtx", str(data) + os.sep, str(config.DISOPRED_FPR)], stdout=log)
        for filename, command in (
            (work / "nn", [bins / "diso_neu_net", data / "weights.dat.nmr_nonpdb", "profile.mtx"]),
            (work / "neighbours", [bins / "diso_neighb", "profile.mtx", data / "dso.lst"]),
            (directory / "disorder.diso", [bins / "combine", data / "weights_comb.dat", "chain.diso", "nn", "neighbours"]),
        ):
            with filename.open("w") as out:
                run(command, stdout=out, env=env)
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
            if len(row) == len(aligned):
                left, right = start - 1, end
            elif start == 1 and end == len(sequence):
                left, right = 0, len(row)
            else:
                columns = [m.start() for m in re.finditer(r"[A-Z-]", row)]
                left = 0 if start == 1 else columns[start - 1]
                right = len(row) if end == len(sequence) else columns[end - 1] + 1
            out.write(f">{header}\n{row[left:right]}\n")


def tool_signature(tools):
    return {
        "installation": str(tools.home), "library": str(tools.library),
        "library_fingerprint": tools.validate(),
        "programs": {str(path): path.stat().st_mtime_ns for path in tools.programs},
        "data": {name: file_sha256(tools.home / "data" / name) for name in crop_tools.DATA_FILES},
    }


def check_source(role, chain, source):
    # DISOPRED2 uses two seven-position terminal windows. The combiner reads four-digit positions.
    if not 14 <= len(chain) <= 9999:
        raise ValueError(f"{role}: DISOPRED3 requires 14–9999 input residues in this adapter, got {len(chain)}")
    if not any(row != chain and row.strip("-") for _, _, row in alignment_rows(source, chain)):
        raise ValueError(f"{role}: {source} needs a homologous row distinct from the query to build a profile")


@dataclass(frozen=True)
class ChainCrop:
    directory: Path
    start: int
    end: int
    rows: int
    digests: dict[str, str]
    elapsed: float | None = None
    cached: bool = False

    def write(self, directory, role, chain):
        directory.mkdir()
        for name in ("disorder.diso", config.A3M_FILENAME):
            shutil.copyfile(self.directory / name, directory / name)
            if file_sha256(directory / name) != self.digests[name]:
                raise ValueError(f"Changed trim output: {self.directory / name}")
        # FASTA headers are role-specific, including for identical chains in both positions.
        fasta = directory / "trimmed.fa"
        fasta.write_text(f">{role}\n{chain[self.start - 1:self.end]}\n", encoding="ascii")
        files = {name: file_sha256(fasta) if name == fasta.name else self.digests[name] for name in ARTIFACTS}
        return {"start": self.start, "end": self.end, "original_length": len(chain),
                "profile_rows": self.rows, "files": files}


def crop_chain(chain, alignment, digest, directory, tools):
    started = time.monotonic()
    directory.mkdir()
    try:
        rows = predict(chain, alignment, directory, tools)
    except subprocess.CalledProcessError as exc:
        log = directory / "tools.log"
        detail = log.read_text(errors="replace").strip() if log.exists() else ""
        raise ValueError(f"{exc} {detail}".strip()) from exc
    start, end = retained_range(directory / "disorder.diso", chain)
    crop_alignment(alignment, directory / config.A3M_FILENAME, chain, start, end)
    if file_sha256(alignment) != digest:
        raise ValueError(f"MSA changed during trimming: {alignment}. Retry the stage.")
    digests = {name: file_sha256(directory / name) for name in ("disorder.diso", config.A3M_FILENAME)}
    return ChainCrop(directory, start, end, rows, digests, time.monotonic() - started)


def verified_crops(output, chains, request):
    """Validate the entire pair before offering either chain to another case."""
    manifest = json.loads((output / config.TRIM_MANIFEST).read_text())
    if manifest.get("request") != request:
        raise ValueError(f"Trim inputs or installation changed in {output}. Use a new result directory.")
    crops = []
    for role, chain in zip(ROLES, chains, strict=True):
        directory = output / role
        region = manifest["chains"][role]
        for name in ARTIFACTS:
            if file_sha256(directory / name) != region["files"][name]:
                raise ValueError(f"Changed trim output: {directory / name}")
        start, end = retained_range(directory / "disorder.diso", chain)
        if (region["start"], region["end"], region["original_length"]) != (start, end, len(chain)):
            raise ValueError(f"Changed original residue range for {role} in {output / config.TRIM_MANIFEST}")
        crops.append(ChainCrop(directory, start, end, region["profile_rows"], region["files"]))
    return crops


class TrimSession:
    """Share one tool snapshot and one in-flight calculation per input within a run."""

    def __init__(self, directory, workers):
        self.directory = directory
        self.workers = workers
        self.lock = Lock()
        self.signature = None
        self.chains = {}
        self.sources = {}
        self.computed = 0
        self.hits = 0
        self.cache = crop_cache.cache_root()

    def source_digest(self, role, chain, source):
        # The per-run index only saves repeated reads. Recheck file changes and
        # keep the actual content hash as the cache identity and manifest value.
        stat = source.stat()
        stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        with self.lock:
            cached = self.sources.get((chain, source))
        if cached and cached[0] == stamp:
            return cached[1]
        check_source(role, chain, source)
        digest = file_sha256(source)
        with self.lock:
            self.sources[chain, source] = stamp, digest
        return digest

    def prepare_tools(self):
        with self.lock:
            if self.signature is None:
                self.tools = crop_tools.resolve(environment.environment_dir(), prepare=True)
                self.signature = tool_signature(self.tools)
                self.settings = crop_settings()
                self.cache_signature = {**self.settings, **self.signature}

    def prefetch(self, chain, source):
        digest = self.source_digest("chain", chain, source)
        self.prepare_tools()
        return self.submit((sha256_str(chain), digest), chain, source)

    def request(self, chains, alignments):
        # Invalid input must fail before any tool downloads.
        sources = {role: self.source_digest(role, chain, source)
                   for role, chain, source in zip(ROLES, chains, alignments, strict=True)}
        self.prepare_tools()
        return {
            **self.settings, "inputs": pair_identity(chains),
            "source_a3m": sources,
            **self.signature,
        }

    def remember(self, keys, crops):
        verified = []
        with self.lock:
            for key, result in zip(keys, crops, strict=True):
                if key not in self.chains:
                    future = Future()
                    future.set_result(result)
                    self.chains[key] = future
                    verified.append((key, result))
        # A resumed pair may predate the persistent cache. Never publish
        # either chain until both have passed verified_crops().
        for key, result in verified:
            with crop_cache.locked_entry(self.cache, crop_cache.cache_key(key, self.cache_signature)) as entry:
                if entry is not None and not entry.exists():
                    crop_cache.store(entry, result)

    def resolve_chain(self, key, chain, source, directory):
        cache_key = crop_cache.cache_key(key, self.cache_signature)
        with crop_cache.locked_entry(self.cache, cache_key) as entry:
            restored = crop_cache.restore(entry, directory)
            if restored is not None:
                rows, digests = restored
                try:
                    start, end = retained_range(directory / "disorder.diso", chain)
                except ValueError:
                    shutil.rmtree(directory)
                else:
                    if file_sha256(source) != key[1]:
                        raise ValueError(f"MSA changed during trimming: {source}. Retry the stage.")
                    with self.lock:
                        self.hits += 1
                    return ChainCrop(directory, start, end, rows, digests, cached=True)
            with self.lock:
                self.computed += 1
            result = crop_chain(chain, source, key[1], directory, self.tools)
            crop_cache.store(entry, result)
            return result

    def submit(self, key, chain, source):
        with self.lock:
            if key not in self.chains:
                directory = self.directory / str(len(self.chains))
                self.chains[key] = self.workers.submit(self.resolve_chain, key, chain, source, directory)
            return self.chains[key]


@contextmanager
def trim_session(root, workers):
    with TemporaryDirectory(prefix=".trim-chains-", dir=root) as tmp:
        pool = ThreadPoolExecutor(workers, thread_name_prefix="trim-chain")
        try:
            yield TrimSession(Path(tmp), pool)
        finally:
            pool.shutdown(cancel_futures=True)


def trim_pair(chains: tuple[str, str], alignments: list[Path], output: Path, *, session=None, emit=print) -> None:
    if session is None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with trim_session(output.parent, 2) as local:
            return trim_pair(chains, alignments, output, session=local, emit=emit)

    request = session.request(chains, alignments)
    keys = [(request["inputs"][role], request["source_a3m"][role]) for role in ROLES]
    if output.exists():
        session.remember(keys, verified_crops(output, chains, request))
        emit(f"Reused DISOPRED3 results: {output}")
        return

    pending = [session.submit(key, chain, path) for key, chain, path in zip(keys, chains, alignments, strict=True)]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".trim-", dir=output.parent) as tmp:
        staged = Path(tmp) / "trim"
        staged.mkdir()
        regions = {}
        for role, chain, alignment, future in zip(ROLES, chains, alignments, pending, strict=True):
            try:
                result = future.result()
                log = result.directory / "tools.log"
                if log.is_file():
                    for line in log.read_text(errors="replace").splitlines():
                        emit(line)
                regions[role] = result.write(staged / role, role, chain)
                if file_sha256(alignment) != request["source_a3m"][role]:
                    raise ValueError(f"MSA changed during trimming: {alignment}. Retry the stage.")
            except (OSError, ValueError) as exc:
                raise ValueError(f"{role}: {exc}") from exc
            timing = "verified previous result" if result.elapsed is None else f"chain calculation {result.elapsed:.2f} s"
            if result.cached:
                timing = "persistent crop cache hit"
            emit(f"{role}: {result.rows} MSA rows, retained original residues {result.start}–{result.end} "
                 f"of {len(chain)} ({timing})")
        (staged / config.TRIM_MANIFEST).write_text(json.dumps({"request": request, "chains": regions}, indent=2) + "\n")
        staged.rename(output)
    emit(f"Wrote trimmed chains and alignments to {output}")


def main(argv=None) -> int:
    parser = cli.command_parser("trim", "裁剪表中各链的无序末端，导出 pairs.tsv、msa_db/ 和 mapping.tsv")
    cli.add_pair_inputs(parser)
    parser.add_argument("--msa-dir", type=Path, metavar="DIR", help="读取本地全长 A3M")
    parser.add_argument("--msa-cpu", "--cpu", "-n", type=cli.positive_int, metavar="N",
                        help="同时裁剪的链数，默认按可用 CPU 自动选择")
    add_output_arguments(parser, "批量导出的新目录或空目录")
    parser.add_argument("--managed-root", type=Path, help=argparse.SUPPRESS)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if args.result_dir is not None:
        return run_individual_stage("trim", argv)
    if args.msa_dir is None:
        parser.error("--msa-dir is required with --output")
    try:
        rows = prediction_rows(args.input)
        if args.managed_root is None:
            if __package__:
                from .trim_table import trim_table
            else:
                from trim_table import trim_table
            return trim_table(rows, args.msa_dir, args.output, args.msa_cpu)
        if len(rows) != 1:
            raise ValueError("Use -o DIR to export a table with multiple pairs")
        chains = rows[0][1]
        register_pair(args.managed_root, chains)
        output = args.output.resolve()
        with trim_session(output.parent, crop_workers(args.msa_cpu, len(set(chains)))) as session:
            trim_pair(chains, find_alignments(args.msa_dir, chains), output, session=session)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"trim: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
