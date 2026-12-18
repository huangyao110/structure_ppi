import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

if __package__:
    from . import cli_options as cli, config
    from .msa_cache import a3m_query, find_cached_alignments, update_msa_index
    from .msa_client import server_urls
    from .utils import build_hash_output_dir, md5_str, protein_records, read_input_sequences, setup_logging
    from .run_report import EVENT_PREFIX
    from .workflow import add_output_arguments, managed_path, register_pair, result_directory, run_individual_stage
else:
    import cli_options as cli
    import config
    from msa_cache import a3m_query, find_cached_alignments, update_msa_index
    from msa_client import server_urls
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


def run_msa_subprocess_pool(
    tasks: list[MsaJob], max_workers: int, timeout: int, msa_server: str | None, combined_log: bool,
    on_ready=None, emit=logging.info,
) -> dict[str, Path]:
    servers = server_urls(msa_server)
    if any(urlsplit(server).hostname == urlsplit(config.COLABFOLD_MSA_URL).hostname for server in servers):
        max_workers = 1
    pending = deque((job, 0) for job in tasks)
    completed = {}
    active = {}
    emit(f"MSA backend: direct HTTP, {max_workers} concurrent jobs, services: {' -> '.join(servers)}")
    client = Path(__file__).resolve().with_name("msa_client.py")
    log_name = config.STAGE_LOG_PATTERN.format(stage="msa")
    try:
        while pending or active:
            while pending and len(active) < max_workers:
                job, attempt = pending.popleft()
                server = servers[attempt]
                job.destination.mkdir(parents=True, exist_ok=True)
                # Each HTTP worker owns a file. Forward its messages only on
                # completion, without redirecting other threads' stdout.
                log_path = (job.staged.parent if combined_log else job.destination) / log_name
                log = log_path.open("a" if attempt and not combined_log else "w", encoding="utf-8")
                try:
                    if not combined_log:
                        print(f"MSA server: {server}", file=log, flush=True)
                    output = job.staged / config.MSA_SERVER_A3M_FILENAME
                    command = [sys.executable, str(client), str(job.fasta), str(output), str(timeout)]
                    process = subprocess.Popen(
                        command, cwd=job.staged, env={**os.environ, config.MSA_SERVER_ENV: server},
                        stdout=log, stderr=subprocess.STDOUT,
                    )
                except OSError as exc:
                    log.close()
                    emit(f"msa: {job.destination.name}: {exc}")
                    continue
                active[process] = job, attempt, log, time.monotonic()
                emit(f"[RUN] {job.destination.name} at {server} -> PID {process.pid}")

            for process, (job, attempt, log, started) in list(active.items()):
                returncode = process.poll()
                if returncode is None and time.monotonic() - started <= timeout:
                    continue
                if returncode is None:
                    process.kill()
                    process.wait()
                log.close()
                if combined_log:
                    for line in Path(log.name).read_text(encoding="utf-8", errors="replace").splitlines():
                        emit(line)
                del active[process]

                server = servers[attempt]
                if returncode is None:
                    reason = f"timeout after {timeout}s"
                elif returncode != 0:
                    detail = ""
                    if not combined_log:
                        detail = (job.destination / log_name).read_text(encoding="utf-8", errors="replace")[-300:]
                    reason = f"exit code {returncode} {detail}".rstrip()
                else:
                    try:
                        completed[job.sequence] = publish_alignment(job)
                        if on_ready:
                            on_ready([completed[job.sequence]])
                        emit(f"[DONE] {completed[job.sequence]} from {server}")
                        continue
                    except (OSError, ValueError) as exc:
                        reason = str(exc)
                message = f"msa: {job.destination.name} failed at {server} ({reason})"
                if attempt + 1 < len(servers):
                    message += f", retrying with {servers[attempt + 1]}"
                    pending.appendleft((job, attempt + 1))
                emit(message)
            if active:
                time.sleep(0.1)
    finally:
        for process, (_, _, log, _) in active.items():
            if process.poll() is None:
                process.kill()
            process.wait()
            log.close()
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
            shutil.copyfile(path, staged)
            if (a3m_query(staged) or "").upper() != seq.upper():
                raise ValueError(f"Shared MSA changed during import: {path}")
            imported[seq] = staged.replace(dest)
    emit(f"Imported {len(imported)} alignments from {source}")
    return imported


def ensure_alignments(
    records: list[tuple[str, str]], output: Path, n_cpu: int = 1,
    timeout: int = config.MSA_TIMEOUT, split_depth: int = config.MSA_HASH_DEPTH, *,
    msa_server: str | None = None, combined_log: bool = False, strict: bool = True,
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
    split_depth: int = config.MSA_HASH_DEPTH, *, msa_server: str | None = None,
    combined_log: bool = False,
    strict: bool = False, msa_dir: Path | None = None, on_ready=None, offline=False, emit=logging.info,
) -> list[Path]:
    sources = []
    for path in fasta_files:
        if not path.exists():
            emit(f"文件不存在: {path}")
            continue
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


def main(argv=None, *, emit=None, on_ready=None):
    parser = cli.command_parser("msa", "按唯一蛋白质序列生成或复用 A3M")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('-i', '--input', type=Path, nargs='+', action='extend', metavar='PATH',
                        help='一个或多个 FASTA、CSV 或目录，例如 -i query.fa target.fa')
    inputs.add_argument('-q', '--query', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('-t', '--target', type=Path, help=argparse.SUPPRESS)
    add_output_arguments(parser, '直接写入 MSA 的目录')
    parser.add_argument('-n', '--cpu', type=int, default=config.MSA_WORKERS,
                       help='并发任务数 (默认: %(default)s)')
    parser.add_argument('--timeout', type=int, default=config.MSA_TIMEOUT,
                       help='每条序列在每个服务上的超时秒数 (默认: %(default)s)')
    parser.add_argument('--depth', type=int, default=config.MSA_HASH_DEPTH,
                       help='统一 hash 分片深度 (默认: %(default)s)')
    parser.add_argument('--msa-server', metavar='URL',
                        help='仅使用指定服务。省略时优先读取 MMSEQS_SERVICE_HOST_URL 和本机的 structppi/msa.toml 配置')
    parser.add_argument("--msa-offline", action="store_true", help="只使用本地比对，不向服务器提交序列")
    parser.add_argument('--msa-dir', type=Path, help='从共享目录导入已校验的 MSA，只补齐缺失项')
    parser.add_argument('--report-events', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--combined-log', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--strict', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--managed-root', type=Path, help=argparse.SUPPRESS)

    args = parser.parse_args(argv)
    if (args.query is None) != (args.target is None):
        parser.error("-q and -t must be used together")
    if args.cpu < 1 or args.timeout < 1:
        parser.error("--cpu and --timeout must be positive")
    if args.result_dir is not None:
        return run_individual_stage("msa", sys.argv[1:] if argv is None else argv)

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
