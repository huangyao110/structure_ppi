import argparse
import fcntl
import json
import logging
import os
import subprocess
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import IO

if __package__:
    from . import cli_options as cli, config
    from .pair_inputs import prediction_rows
    from .msa_cache import a3m_query, copy_alignment, find_cached_alignments, merge_msa_directories, update_msa_index
    from .msa_client import ServerPlan, ServerSelection, is_colabfold, server_plan
    from .utils import build_hash_output_dir, md5_str, protein_records, read_input_sequences, setup_logging
    from .run_report import EVENT_PREFIX
    from .workflow import add_output_arguments, managed_path, register_pair, result_directory, run_individual_stage
else:
    import cli_options as cli
    import config
    from pair_inputs import prediction_rows
    from msa_cache import a3m_query, copy_alignment, find_cached_alignments, merge_msa_directories, update_msa_index
    from msa_client import ServerPlan, ServerSelection, is_colabfold, server_plan
    from utils import build_hash_output_dir, md5_str, protein_records, read_input_sequences, setup_logging
    from run_report import EVENT_PREFIX
    from workflow import add_output_arguments, managed_path, register_pair, result_directory, run_individual_stage


@dataclass(frozen=True)
class MsaJob:
    sequence: str
    fasta: Path
    staged: Path
    destination: Path


def publish_alignment(job: MsaJob) -> Path:
    alignment = job.staged / config.MSA_SERVER_A3M_FILENAME
    query = a3m_query(alignment)
    if query is None or query.upper() != job.sequence.upper():
        raise ValueError(f"{alignment.name} is missing or its first sequence does not match the input")

    return alignment.replace(job.destination / config.A3M_FILENAME)


def colabfold_slot(*, wait: bool) -> IO | None:
    """Serialize public tickets across workflows using the same user cache."""
    cache = Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser() / "structppi"
    cache.mkdir(parents=True, exist_ok=True)
    slot = (cache / "colabfold.lock").open("a")
    try:
        fcntl.flock(slot, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        slot.close()
        return None
    except BaseException:
        slot.close()
        raise
    return slot


@dataclass
class MsaRequest:
    job: MsaJob
    server: str
    process: subprocess.Popen
    log: Path
    started: float
    slot: IO | None = None

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        if self.slot is not None:
            self.slot.close()

    def finish(self, code, timeout, combined_log, emit):
        self.close()
        if combined_log:
            for line in self.log.read_text(encoding="utf-8", errors="replace").splitlines():
                emit(line)
        if code is None:
            return f"timeout after {timeout}s"
        if code:
            detail = "" if combined_log else self.log.read_text(encoding="utf-8", errors="replace")[-300:]
            return f"exit code {code} {detail}".rstrip()
        try:
            publish_alignment(self.job)
        except (OSError, ValueError) as exc:
            return str(exc)
        return None


def start_msa_request(job, server, timeout, combined_log, retry, slot):
    job.destination.mkdir(parents=True, exist_ok=True)
    log_path = (job.staged.parent if combined_log else job.destination) / config.STAGE_LOG_PATTERN.format(stage="msa")
    client = Path(__file__).resolve().with_name("msa_client.py")
    command = [sys.executable, str(client), str(job.fasta), str(job.staged / config.MSA_SERVER_A3M_FILENAME), str(timeout)]
    env = {**os.environ, config.MSA_SERVER_ENV: server}
    if slot is not None:
        env.pop(config.MSA_USERNAME_ENV, None)
        env.pop(config.MSA_PASSWORD_ENV, None)
    with log_path.open("a" if retry and not combined_log else "w", encoding="utf-8") as log:
        if not combined_log:
            print(f"MSA server: {server}", file=log, flush=True)
        process = subprocess.Popen(command, cwd=job.staged, env=env, stdout=log, stderr=subprocess.STDOUT)
    return MsaRequest(job, server, process, log_path, time.monotonic(), slot)


def select_service(plan: ServerPlan, retry, active):
    """Prefer the primary for the first job. A busy public slot never blocks local work."""
    server = retry or plan.primary
    if is_colabfold(server):
        return server, colabfold_slot(wait=True)
    if not retry and plan.parallel and active and not any(request.slot for request in active):
        if slot := colabfold_slot(wait=False):
            return plan.parallel, slot
    return server, None


def run_msa_subprocess_pool(
    tasks: list[MsaJob], max_workers: int, timeout: int, msa_server: ServerSelection, combined_log: bool,
    on_ready=None, emit=logging.info,
) -> dict[str, Path]:
    plan = server_plan(msa_server)
    if is_colabfold(plan.primary) or (plan.fallback and is_colabfold(plan.fallback)):
        # A sequential fallback must never wait on a ticket owned by this pool.
        max_workers = 1
    services = plan.primary
    if plan.parallel:
        services += f" + {plan.parallel} (serial)"
    elif plan.fallback:
        services += f" -> {plan.fallback}"
    emit(f"MSA backend: direct HTTP, {max_workers} concurrent jobs, services: {services}")
    pending = deque((job, None) for job in tasks)
    completed, counts = {}, Counter()
    active = []
    try:
        while pending or active:
            while pending and len(active) < max_workers:
                job, retry = pending.popleft()
                server, slot = select_service(plan, retry, active)
                try:
                    request = start_msa_request(job, server, timeout, combined_log, retry, slot)
                except OSError as exc:
                    if slot is not None:
                        slot.close()
                    emit(f"msa: {job.destination.name}: {exc}")
                    continue
                active.append(request)
                emit(f"[RUN] {job.destination.name} at {server} -> PID {request.process.pid}")

            for request in active.copy():
                code = request.process.poll()
                if code is None and time.monotonic() - request.started <= timeout:
                    continue
                reason = request.finish(code, timeout, combined_log, emit)
                active.remove(request)
                job, server = request.job, request.server
                if reason is None:
                    path = job.destination / config.A3M_FILENAME
                    completed[job.sequence] = path
                    counts[server] += 1
                    if on_ready:
                        on_ready([path])
                    emit(f"[DONE] {path} from {server}")
                    continue
                message = f"msa: {job.destination.name} failed at {server} ({reason})"
                if server == plan.parallel:
                    # Never turn a private failure into a public submission.
                    retry = plan.primary
                    plan = ServerPlan(plan.primary)
                    message += ", disabling parallel ColabFold for this batch"
                else:
                    retry = plan.fallback if server == plan.primary else None
                if retry:
                    pending.appendleft((job, retry))
                    message += f", retrying with {retry}"
                emit(message)
            if active and (not pending or len(active) == max_workers):
                time.sleep(0.1)
    finally:
        for request in active:
            request.close()
    if counts:
        emit("MSA completed by service: " + ", ".join(f"{url}={n}" for url, n in counts.items()))
    return completed


def import_alignments(source, output, sequences, split_depth, emit=logging.info):
    """Copy verified hits once under the destination lock. The shared cache stays read-only."""
    source = source.expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"MSA cache directory does not exist: {source}")
    if source == output or not sequences:
        return {}
    matches = find_cached_alignments(source, sequences)
    imported = {}
    with TemporaryDirectory(prefix=config.MSA_WORK_PREFIX, dir=output) as temp:
        for seq, path in matches.items():
            folder = build_hash_output_dir(output, md5_str(seq), split_depth)
            dest = managed_path(output, folder / config.A3M_FILENAME)
            dest.parent.mkdir(parents=True, exist_ok=True)
            staged = Path(temp) / dest.name
            copy_alignment(path, staged, seq)
            imported[seq] = staged.replace(dest)
    emit(f"Imported {len(imported)} alignments from {source}")
    return imported


def ensure_alignments(
    records: list[tuple[str, str]], output: Path, n_cpu: int = 1,
    timeout: int = config.MSA_TIMEOUT, split_depth: int = config.MSA_HASH_DEPTH, *,
    msa_server: ServerSelection = None, combined_log: bool = False, strict: bool = True,
    msa_dir: Path | None = None, on_ready=None, offline=False, emit=logging.info,
) -> dict[str, Path]:
    headers_by_sequence = {}
    for header, sequence in records:
        headers_by_sequence.setdefault(sequence, header)
    if not headers_by_sequence:
        if strict:
            raise ValueError("No MSA jobs found")
        return {}

    with result_directory(output) as output:
        alignments = find_cached_alignments(output, headers_by_sequence, split_depth)
        if msa_dir is not None:
            wanted = [seq for seq in headers_by_sequence if seq not in alignments]
            alignments.update(import_alignments(msa_dir, output, wanted, split_depth, emit))
        if on_ready and alignments:
            on_ready(alignments.values())
        missing = [sequence for sequence in headers_by_sequence if sequence not in alignments]
        emit(f"MSA cache: {len(alignments)} reused, {len(missing)} missing")
        if missing and offline:
            emit(f"Offline MSA cache miss for {len(missing)} sequence(s)")
        if missing and not offline:
            with TemporaryDirectory(prefix=config.MSA_WORK_PREFIX, dir=output) as temporary:
                tasks = []
                for index, sequence in enumerate(missing, 1):
                    work = Path(temporary) / str(index)
                    staged = work / "output"
                    staged.mkdir(parents=True)
                    fasta = work / "query.fasta"
                    fasta.write_text(f">{headers_by_sequence[sequence]}\n{sequence}\n", encoding="utf-8")
                    destination = build_hash_output_dir(output, md5_str(sequence), split_depth)
                    tasks.append(MsaJob(sequence, fasta, staged, destination))
                alignments.update(run_msa_subprocess_pool(
                    tasks, min(max(1, n_cpu), len(tasks)), timeout, msa_server, combined_log, on_ready, emit,
                ))

        if alignments:
            update_msa_index(output, alignments)
    failed = len(headers_by_sequence) - len(alignments)
    if failed and strict:
        raise RuntimeError(f"MSA failed for {failed} of {len(headers_by_sequence)} jobs")
    return alignments


def run_msa_parallel(
    fasta_files: list[Path], save_dir: Path, n_cpu: int = 1, timeout: int = config.MSA_TIMEOUT,
    split_depth: int = config.MSA_HASH_DEPTH, *, msa_server: ServerSelection = None,
    combined_log: bool = False,
    strict: bool = False, msa_dir: Path | None = None, on_ready=None, offline=False, emit=logging.info,
) -> list[Path]:
    sources = []
    for path in fasta_files:
        if not path.exists():
            emit(f"文件不存在: {path}")
            continue
        if path.suffix.lower() in (".tsv", ".txt"):
            sequences = dict.fromkeys(seq for _, pair in prediction_rows(path) for seq in pair)
            headers = [md5_str(seq) for seq in sequences]
        else:
            headers, sequences = read_input_sequences(path)
        if len(headers) != len(sequences):
            raise ValueError(f"Invalid FASTA records in {path}")
        sources.extend((path, header, sequence.upper()) for header, sequence in zip(headers, sequences))
    records = [(header, sequence) for _, header, sequence in sources]
    alignments = ensure_alignments(records, Path(save_dir), n_cpu, timeout, split_depth,
                                  msa_server=msa_server, combined_log=combined_log, strict=strict,
                                  msa_dir=msa_dir, on_ready=on_ready, offline=offline, emit=emit)
    for path, header, sequence in sources:
        if sequence in alignments:
            emit(f"{path} {header} -> {alignments[sequence]}")
    return [path.parent for path in alignments.values()]


def input_files(paths: list[Path]) -> list[Path]:
    suffixes = {".fa", ".faa", ".fasta", ".csv"}
    files = []
    for path in paths:
        if path.is_dir():
            entries = sorted(p for p in path.iterdir() if p.suffix.lower() in suffixes and p.is_file())
            if not entries:
                raise ValueError(f"目录中未找到 FASTA/CSV 文件: {path}")
            files.extend(entries)
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(f"输入路径不存在: {path}")
    return list(dict.fromkeys(files))


def run_query_target_msa(query: Path, target: Path, output: Path, *, managed_root: Path | None = None,
                         emit=logging.info, **options) -> None:
    queries, targets = protein_records(query), protein_records(target)
    by_role = {"query": queries, "target": targets}
    if managed_root is not None and len(queries) == len(targets) == 1:
        register_pair(managed_root, (queries[0][1], targets[0][1]))
    alignments = ensure_alignments(queries + targets, output, strict=False, emit=emit, **options)
    missing = []
    for role, records in by_role.items():
        for record_id, sequence in records:
            path = alignments.get(sequence)
            if path is None:
                missing.append(f"{role} {record_id}")
            else:
                emit(f"{role} {record_id} -> {path}")
    if missing:
        raise RuntimeError(f"No valid A3M for {', '.join(missing)}")


def report_alignments(paths):
    print(EVENT_PREFIX + json.dumps({"alignments": [str(path) for path in paths]}), flush=True)


def add_main(argv, emit=None):
    # Also accept the shorthand "msa add msa-dir a, b, msa-out c".
    if argv[:1] == ["msa-dir"]:
        argv = [f"--{arg}" if arg in ("msa-dir", "msa-out") else arg for arg in argv]
    parser = cli.command_parser("msa add", "离线合并 MSA 目录，按首条序列去重，重复时保留先读到的完整比对")
    parser.add_argument("-i", "--msa-dir", nargs="+", action="extend", required=True, metavar="DIR",
                        help="输入目录，可用空格或逗号分隔，也可重复指定")
    parser.add_argument("-o", "--msa-out", "--output", type=Path, required=True, metavar="DIR",
                        help="新建或空的输出目录，可直接作为 --msa-dir 复用")
    parser.add_argument("--depth", type=int, default=config.MSA_HASH_DEPTH,
                        help="输出目录的 hash 分片深度，0 表示不分片（默认 %(default)s）")
    args = parser.parse_args(argv)
    if args.depth < 0:
        parser.error("--depth must be nonnegative")
    try:
        sources = []
        for value in args.msa_dir:
            # An existing path may itself contain a comma.
            if "," in value and not Path(value).expanduser().is_dir():
                sources.extend(Path(part.strip()) for part in value.split(",") if part.strip())
            elif value:
                sources.append(Path(value))
        if not sources:
            parser.error("--msa-dir requires at least one directory")
        merge_msa_directories(sources, args.msa_out, args.depth, emit=emit or print)
    except (OSError, RuntimeError, ValueError) as exc:
        message = f"msa add: {exc}"
        if emit is None:
            print(message, file=sys.stderr)
        else:
            emit(message)
        return 1
    return 0


def main(argv=None, *, emit=None, on_ready=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["add"]:
        return add_main(argv[1:], emit)
    parser = cli.command_parser("msa", "按唯一蛋白质序列生成或复用 A3M。用 msa add 离线合并已有比对目录。")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('-i', '--input', type=Path, nargs='+', action='extend', metavar='PATH',
                        help='配对 TSV、单链 FASTA、CSV 或目录，例如 -i query.fa target.fa')
    inputs.add_argument('-q', '--query', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('-t', '--target', type=Path, help=argparse.SUPPRESS)
    add_output_arguments(parser, '直接写入 MSA 的目录')
    cli.add_msa_search_options(parser, standalone=True)
    parser.add_argument('--depth', type=int, default=config.MSA_HASH_DEPTH,
                       help='统一 hash 分片深度 (默认: %(default)s)')
    parser.add_argument('--report-events', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--combined-log', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--strict', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--managed-root', type=Path, help=argparse.SUPPRESS)

    args = parser.parse_args(argv)
    if (args.query is None) != (args.target is None):
        parser.error("-q and -t must be used together")
    if args.result_dir is not None:
        return run_individual_stage("msa", argv)

    if emit is None:
        setup_logging()
        emit = logging.info

    start_time = time.monotonic()
    options = dict(
        n_cpu=args.cpu, timeout=args.timeout, split_depth=args.depth,
        msa_server=args.msa_server, combined_log=args.combined_log, msa_dir=args.msa_dir,
        on_ready=on_ready or (report_alignments if args.report_events else None), offline=args.msa_offline, emit=emit,
    )
    try:
        if args.query is not None:
            run_query_target_msa(args.query, args.target, args.output, managed_root=args.managed_root, **options)
        else:
            fasta_files = input_files(args.input)
            emit(f"找到 {len(fasta_files)} 个输入文件")
            run_msa_parallel(fasta_files, args.output, strict=True, **options)
    except (OSError, RuntimeError, ValueError) as exc:
        emit(f"msa: {exc}")
        return 1
    elapsed = time.monotonic() - start_time

    emit(f"总计耗时: {elapsed:.1f}秒")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
