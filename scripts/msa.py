import argparse
import logging
import os
import re
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from Bio import SeqIO

if __package__:
    from . import config
    from .msa_cache import a3m_query, find_cached_alignments, update_msa_index
    from .msa_client import server_urls
    from .utils import build_hash_output_dir, md5_str, read_input_sequences, setup_logging
    from .workflow import add_output_arguments, register_pair, result_directory, run_individual_stage
else:
    import config
    from msa_cache import a3m_query, find_cached_alignments, update_msa_index
    from msa_client import server_urls
    from utils import build_hash_output_dir, md5_str, read_input_sequences, setup_logging
    from workflow import add_output_arguments, register_pair, result_directory, run_individual_stage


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
) -> dict[str, Path]:
    servers = server_urls(msa_server)
    if any(urlsplit(server).hostname == urlsplit(config.COLABFOLD_MSA_URL).hostname for server in servers):
        max_workers = 1
    pending = deque((job, 0) for job in tasks)
    completed = {}
    active = {}
    logging.info("MSA backend: direct HTTP, %d concurrent jobs, services: %s", max_workers, " -> ".join(servers))
    client = Path(__file__).resolve().with_name("msa_client.py")
    log_name = config.STAGE_LOG_PATTERN.format(stage="msa")
    try:
        while pending or active:
            while pending and len(active) < max_workers:
                job, attempt = pending.popleft()
                server = servers[attempt]
                job.destination.mkdir(parents=True, exist_ok=True)
                log_path = job.destination / log_name
                log = None if combined_log else log_path.open("a" if attempt else "w", encoding="utf-8")
                try:
                    if log is not None:
                        print(f"MSA server: {server}", file=log, flush=True)
                    output = job.staged / config.MSA_SERVER_A3M_FILENAME
                    command = [sys.executable, str(client), str(job.fasta), str(output), str(timeout)]
                    process = subprocess.Popen(
                        command, cwd=job.staged, env={**os.environ, config.MSA_SERVER_ENV: server},
                        stdout=log, stderr=subprocess.STDOUT,
                    )
                except OSError as exc:
                    if log is not None:
                        log.close()
                    logging.error("[ERROR] %s: %s", job.destination.name, exc)
                    continue
                active[process] = job, attempt, log, time.monotonic()
                logging.info("[RUN] %s at %s -> PID %s", job.destination.name, server, process.pid)

            for process, (job, attempt, log, started) in list(active.items()):
                returncode = process.poll()
                if returncode is None and time.monotonic() - started <= timeout:
                    continue
                if returncode is None:
                    process.kill()
                    process.wait()
                if log is not None:
                    log.close()
                del active[process]

                server = servers[attempt]
                if returncode is None:
                    reason = f"timeout after {timeout}s"
                elif returncode != 0:
                    detail = ""
                    if log is not None:
                        detail = (job.destination / log_name).read_text(encoding="utf-8", errors="replace")[-300:]
                    reason = f"exit code {returncode} {detail}".rstrip()
                else:
                    try:
                        completed[job.sequence] = publish_alignment(job)
                        logging.info("[DONE] %s from %s", completed[job.sequence], server)
                        continue
                    except (OSError, ValueError) as exc:
                        reason = str(exc)
                message = f"msa: {job.destination.name} failed at {server} ({reason})"
                if attempt + 1 < len(servers):
                    message += f", retrying with {servers[attempt + 1]}"
                    pending.appendleft((job, attempt + 1))
                print(message, file=sys.stderr, flush=True)
            if active:
                time.sleep(0.1)
    finally:
        for process, (_, _, log, _) in active.items():
            if process.poll() is None:
                process.kill()
            process.wait()
            if log is not None:
                log.close()
    return completed


def ensure_alignments(
    records: list[tuple[str, str]], output: Path, n_cpu: int = 1,
    timeout: int = config.MSA_TIMEOUT, split_depth: int = config.MSA_HASH_DEPTH, *,
    msa_server: str | None = None, combined_log: bool = False, strict: bool = True,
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
        missing = [sequence for sequence in headers_by_sequence if sequence not in alignments]
        logging.info("MSA cache: %d reused, %d missing", len(alignments), len(missing))
        if missing:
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
                    tasks, min(max(1, n_cpu), len(tasks)), timeout, msa_server, combined_log,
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
    strict: bool = False,
) -> list[Path]:
    sources = []
    for path in fasta_files:
        if not path.exists():
            logging.warning("文件不存在: %s", path)
            continue
        headers, sequences = read_input_sequences(path)
        if len(headers) != len(sequences):
            raise ValueError(f"Invalid FASTA records in {path}")
        sources.extend((path, header, sequence.upper()) for header, sequence in zip(headers, sequences))
    records = [(header, sequence) for _, header, sequence in sources]
    alignments = ensure_alignments(records, Path(save_dir), n_cpu, timeout, split_depth,
                                  msa_server=msa_server, combined_log=combined_log, strict=strict)
    for path, header, sequence in sources:
        if sequence in alignments:
            logging.info("%s %s -> %s", path, header, alignments[sequence])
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


def run_query_target_msa(query: Path, target: Path, output: Path, *, managed_root: Path | None = None, **options) -> None:
    by_role = {}
    for role, path in (("query", query), ("target", target)):
        records = []
        for record in SeqIO.parse(path, "fasta"):
            sequence = str(record.seq).upper()
            if not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWYX]+", sequence):
                raise ValueError(f"{role} {path}: record {record.id!r} must be an ungapped protein sequence")
            records.append((record.id, sequence))
        if not records:
            raise ValueError(f"{role} {path} does not contain any FASTA records")
        by_role[role] = records

    queries, targets = by_role["query"], by_role["target"]
    if managed_root is not None and len(queries) == len(targets) == 1:
        register_pair(managed_root, (queries[0][1], targets[0][1]))
    alignments = ensure_alignments(queries + targets, output, strict=False, **options)
    missing = []
    for role, records in by_role.items():
        for record_id, sequence in records:
            path = alignments.get(sequence)
            if path is None:
                missing.append(f"{role} {record_id}")
            else:
                logging.info("%s %s -> %s", role, record_id, path)
    if missing:
        raise RuntimeError(f"No valid A3M for {', '.join(missing)}")


def main():
    parser = argparse.ArgumentParser(prog="structppi msa", description='按唯一蛋白质序列生成或复用 A3M')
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
    parser.add_argument('--msa-server', help='仅使用指定服务。默认优先 ColabFold，失败时切换到 DeepFold plmMSA')
    parser.add_argument('--combined-log', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--strict', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--managed-root', type=Path, help=argparse.SUPPRESS)

    args = parser.parse_args()
    if (args.query is None) != (args.target is None):
        parser.error("-q and -t must be used together")
    if args.cpu < 1 or args.timeout < 1:
        parser.error("--cpu and --timeout must be positive")
    if args.result_dir is not None:
        return run_individual_stage("msa", sys.argv[1:])

    setup_logging()

    start_time = time.monotonic()
    options = dict(
        n_cpu=args.cpu, timeout=args.timeout, split_depth=args.depth,
        msa_server=args.msa_server, combined_log=args.combined_log,
    )
    try:
        if args.query is not None:
            run_query_target_msa(args.query, args.target, args.output, managed_root=args.managed_root, **options)
        else:
            fasta_files = input_files(args.input)
            logging.info(f"找到 {len(fasta_files)} 个输入文件")
            run_msa_parallel(fasta_files, args.output, strict=True, **options)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"msa: {exc}", file=sys.stderr)
        return 1
    elapsed = time.monotonic() - start_time

    logging.info(f"总计耗时: {elapsed:.1f}秒")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
