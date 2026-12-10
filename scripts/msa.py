import argparse
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from Bio import SeqIO

if __package__:
    from . import config
    from .msa_cache import a3m_query, find_cached_alignments, update_msa_index
    from .utils import build_hash_output_dir, md5_str, read_input_sequences, setup_logging
    from .workflow import add_output_arguments, register_pair, result_directory, run_individual_stage
else:
    import config
    from msa_cache import a3m_query, find_cached_alignments, update_msa_index
    from utils import build_hash_output_dir, md5_str, read_input_sequences, setup_logging
    from workflow import add_output_arguments, register_pair, result_directory, run_individual_stage


@dataclass(frozen=True)
class MsaJob:
    sequence: str
    fasta: Path
    staged: Path
    destination: Path


def publish_alignment(job: MsaJob) -> Path:
    alignment = job.staged / config.PROTENIX_A3M_FILENAME
    query = a3m_query(alignment)
    if query is None or query.upper() != job.sequence.upper():
        raise ValueError(f"{alignment.name} is missing or its first sequence does not match the input")

    for path in job.staged.iterdir():
        if path == alignment:
            continue
        destination = job.destination / path.name
        if path.is_dir() and destination.exists():
            shutil.copytree(path, destination, dirs_exist_ok=True)
        else:
            path.replace(destination)
    return alignment.replace(job.destination / config.A3M_FILENAME)


def run_msa_subprocess_pool(
    tasks: list[MsaJob], max_workers: int, timeout: int, protenix: str, combined_log: bool,
) -> dict[str, Path]:
    pending = deque(tasks)
    completed = {}
    active = {}
    backend_env = os.environ.copy()
    backend_env.setdefault(config.MSA_SERVER_ENV, config.MSA_SERVER_URL)
    log_name = config.STAGE_LOG_PATTERN.format(stage="msa")
    try:
        while pending or active:
            while pending and len(active) < max_workers:
                job = pending.popleft()
                job.destination.mkdir(parents=True, exist_ok=True)
                log_path = job.destination / log_name
                log = None if combined_log else log_path.open("w", encoding="utf-8")
                try:
                    process = subprocess.Popen(
                        [protenix, "msa", "--input", str(job.fasta), "--out_dir", str(job.staged)],
                        cwd=job.staged, env=backend_env, stdout=log, stderr=subprocess.STDOUT,
                    )
                except OSError as exc:
                    if log is not None:
                        log.close()
                    logging.error("[ERROR] %s: %s", job.destination.name, exc)
                    continue
                active[process] = job, log, time.monotonic()
                logging.info("[RUN] %s -> PID %s", job.destination.name, process.pid)

            for process, (job, log, started) in list(active.items()):
                returncode = process.poll()
                if returncode is None and time.monotonic() - started <= timeout:
                    continue
                if returncode is None:
                    process.kill()
                    process.wait()
                if log is not None:
                    log.close()
                del active[process]

                if returncode is None:
                    logging.error("[TIMEOUT] %s 处理超时", job.destination.name)
                elif returncode != 0:
                    detail = ""
                    if log is not None:
                        detail = (job.destination / log_name).read_text(encoding="utf-8", errors="replace")[-300:]
                    logging.error("[ERROR] %s: code=%s %s", job.destination.name, returncode, detail)
                else:
                    try:
                        completed[job.sequence] = publish_alignment(job)
                        logging.info("[DONE] %s", completed[job.sequence])
                    except (OSError, ValueError) as exc:
                        logging.error("[ERROR] %s: %s", job.destination.name, exc)
            if active:
                time.sleep(0.1)
    finally:
        for process, (_, log, _) in active.items():
            if process.poll() is None:
                process.kill()
            process.wait()
            if log is not None:
                log.close()
    return completed


def ensure_alignments(
    records: list[tuple[str, str]], output: Path, n_cpu: int = 1,
    timeout: int = config.MSA_TIMEOUT, split_depth: int = config.MSA_HASH_DEPTH, *,
    protenix: str | None = None, combined_log: bool = False, strict: bool = True,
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
            requested = protenix or os.environ.get(config.PROTENIX_ENV)
            executable = shutil.which(requested or "protenix")
            if not executable and requested is None:
                executable = shutil.which(config.PROTENIX_FALLBACK.expanduser())
            if not executable:
                raise FileNotFoundError(f"Cannot execute {requested or 'protenix'}; run check or provide --protenix")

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
                    tasks, min(max(1, n_cpu), len(tasks)), timeout, str(Path(executable).resolve()), combined_log,
                ))

        if alignments:
            update_msa_index(output, alignments)
    failed = len(headers_by_sequence) - len(alignments)
    if failed and strict:
        raise RuntimeError(f"MSA failed for {failed} of {len(headers_by_sequence)} jobs")
    return alignments


def run_msa_parallel(
    fasta_files: list[Path], save_dir: Path, n_cpu: int = 1, timeout: int = config.MSA_TIMEOUT,
    split_depth: int = config.MSA_HASH_DEPTH, *, protenix: str | None = None, combined_log: bool = False,
    strict: bool = False,
) -> list[Path]:
    records = []
    for path in fasta_files:
        if not path.exists():
            logging.warning("文件不存在: %s", path)
            continue
        headers, sequences = read_input_sequences(path)
        if len(headers) != len(sequences):
            raise ValueError(f"Invalid FASTA records in {path}")
        records.extend(zip(headers, sequences))
    alignments = ensure_alignments(records, Path(save_dir), n_cpu, timeout, split_depth,
                                  protenix=protenix, combined_log=combined_log, strict=strict)
    return [path.parent for path in alignments.values()]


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
    parser = argparse.ArgumentParser(prog="main.py msa", description='并行MSA处理工具（Protenix）')
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('-i', '--input', type=Path, help='输入的 FASTA/CSV 文件或目录')
    inputs.add_argument('-q', '--query', type=Path, help='query FASTA，须与 -t 一同使用')
    parser.add_argument('-t', '--target', type=Path, help='target FASTA，须与 -q 一同使用')
    add_output_arguments(parser, '直接写入 MSA 的目录')
    parser.add_argument('-n', '--cpu', type=int, default=config.MSA_WORKERS,
                       help='并发任务数 (默认: %(default)s)')
    parser.add_argument('--timeout', type=int, default=config.MSA_TIMEOUT,
                       help='单个任务超时时间（秒）(默认: %(default)s)')
    parser.add_argument('--depth', type=int, default=config.MSA_HASH_DEPTH,
                       help='统一 hash 分片深度 (默认: %(default)s)')
    parser.add_argument('--protenix', help='Path to the Protenix executable')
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
        protenix=args.protenix, combined_log=args.combined_log,
    )
    try:
        if args.query is not None:
            run_query_target_msa(args.query, args.target, args.output, managed_root=args.managed_root, **options)
        else:
            input_path = args.input
            if input_path.is_file():
                fasta_files = [input_path]
            elif input_path.is_dir():
                fasta_files = [
                    path for pattern in ('*.fasta', '*.fa', '*.faa', '*.csv')
                    for path in input_path.glob(pattern)
                ]
                if not fasta_files:
                    raise ValueError(f"目录中未找到 FASTA/CSV 文件: {input_path}")
            else:
                raise FileNotFoundError(f"输入路径不存在: {input_path}")
            logging.info(f"找到 {len(fasta_files)} 个输入文件")
            logging.info(f"使用 {args.cpu} 个并发任务槽")
            run_msa_parallel(fasta_files, args.output, strict=True, **options)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"msa: {exc}", file=sys.stderr)
        return 1
    elapsed = time.monotonic() - start_time

    logging.info(f"总计耗时: {elapsed:.1f}秒")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
