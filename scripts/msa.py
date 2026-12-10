import argparse
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List, Optional, Tuple

from Bio import SeqIO

DEFAULT_PROTENIX = "/home/zlab/miniconda3/envs/protenix/bin/protenix"

try:
    from .workflow import add_output_arguments, register_pair, run_individual_stage
    from .utils import (
        build_hash_output_dir,
        md5_str,
        read_hash_dir_map,
        read_input_sequences,
        setup_logging,
        write_hash_dir_map,
    )
except ImportError:
    current_dir = Path(__file__).resolve().parent
    if str(current_dir) not in sys.path:
        sys.path.insert(0, str(current_dir))
    from workflow import add_output_arguments, register_pair, run_individual_stage
    from utils import (
        build_hash_output_dir,
        md5_str,
        read_hash_dir_map,
        read_input_sequences,
        setup_logging,
        write_hash_dir_map,
    )


def write_single_fasta(header: str, seq: str, output_file: Path):
    """写入单条序列到FASTA文件"""
    with open(output_file, 'w') as f:
        f.write(f">{header}\n{seq}\n")


def unique_output_dir(candidate: Path, used_output_dirs: set[Path]) -> Path:
    output_dir = candidate
    index = 1
    while output_dir in used_output_dirs:
        output_dir = candidate.with_name(f"{candidate.name}_{index}")
        index += 1
    used_output_dirs.add(output_dir)
    return output_dir


def collect_msa_tasks(
    input_path: Path,
    save_dir: Path,
    split_depth: int = 2,
    used_output_dirs: Optional[set[Path]] = None,
    mappings: Optional[List[Tuple[str, str]]] = None
) -> List[Tuple[Path, Path]]:
    """
    递归收集所有需要执行的MSA任务
    返回: [(fasta_file, output_dir), ...]
    """
    tasks = []
    if used_output_dirs is None:
        used_output_dirs = set()
    headers, seqs = read_input_sequences(input_path)
    if not headers:
        logging.warning(f"未从 {input_path} 读取到有效序列")
        return tasks

    if len(headers) == 1:
        seq = seqs[0]
        digest = md5_str(seq)
        output_dir = build_hash_output_dir(save_dir, digest, split_depth)
        output_dir = unique_output_dir(output_dir, used_output_dirs)
        if mappings is not None:
            mappings.append((digest, str(output_dir.relative_to(save_dir))))
        if input_path.suffix == ".fasta":
            tasks.append((input_path, output_dir))
        else:
            temp_dir = save_dir / "_temp_split"
            temp_dir.mkdir(parents=True, exist_ok=True)
            temp_file = temp_dir / f"{digest}.fasta"
            write_single_fasta(headers[0], seq, temp_file)
            tasks.append((temp_file, output_dir))
    else:
        logging.info(f"检测到 {input_path} 包含 {len(headers)} 条序列，准备拆分...")
        for i, (header, seq) in enumerate(zip(headers, seqs)):
            temp_dir = save_dir / "_temp_split"
            temp_dir.mkdir(parents=True, exist_ok=True)
            digest = md5_str(seq)
            temp_file = temp_dir / f"{i:03d}_{digest}.fasta"

            write_single_fasta(header, seq, temp_file)
            tasks.extend(
                collect_msa_tasks(
                    temp_file,
                    save_dir,
                    split_depth=split_depth,
                    used_output_dirs=used_output_dirs,
                    mappings=mappings
                )
            )

    return tasks


def build_msa_command(fasta_file: Path, output_dir: Path, protenix: str = DEFAULT_PROTENIX) -> List[str]:
    return [
        protenix,
        "msa",
        "--input", str(fasta_file),
        "--out_dir", str(output_dir)
    ]


def has_alignment(fasta_file: Path, result_file: Path) -> bool:
    if not result_file.is_file() or result_file.stat().st_size == 0:
        return False
    _, sequences = read_input_sequences(fasta_file)
    with result_file.open() as handle:
        query = next(SeqIO.parse(handle, "fasta"), None)
    return query is not None and str(query.seq).upper() == sequences[0].upper()


def split_existing_tasks(tasks: List[Tuple[Path, Path]]) -> Tuple[List[Tuple[Path, Path]], List[Tuple[Path, Path]]]:
    pending, existing = [], []
    for fasta_file, output_dir in tasks:
        result_file = output_dir / "0.a3m"
        if has_alignment(fasta_file, result_file):
            existing.append((fasta_file, output_dir))
        else:
            pending.append((fasta_file, output_dir))
    return pending, existing


def run_msa_subprocess_pool(
    tasks: List[Tuple[Path, Path]],
    max_workers: int,
    timeout: int,
    protenix: str = DEFAULT_PROTENIX,
    combined_log: bool = False,
) -> Tuple[List[Path], List[str]]:
    pending_queue = deque(tasks)
    successful: List[Path] = []
    failed: List[str] = []
    active: List[dict] = []

    while pending_queue or active:
        while pending_queue and len(active) < max_workers:
            fasta_file, output_dir = pending_queue.popleft()
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "0.a3m").unlink(missing_ok=True)
            log_file = None if combined_log else (output_dir / "msa.log").open("w", encoding="utf-8")
            try:
                process = subprocess.Popen(
                    build_msa_command(fasta_file.resolve(), output_dir.resolve(), protenix),
                    cwd=output_dir if combined_log else None,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                )
            except OSError as exc:
                if log_file is not None:
                    log_file.close()
                logging.error(f"[ERROR] {fasta_file.name}: {exc}")
                failed.append(fasta_file.name)
                continue
            active.append(
                {
                    "process": process,
                    "fasta_file": fasta_file,
                    "output_dir": output_dir,
                    "start_time": time.time(),
                    "log_file": log_file,
                }
            )
            logging.info(f"[RUN] 处理 {fasta_file.name} -> PID {process.pid}")

        still_running = []
        for item in active:
            process = item["process"]
            fasta_file = item["fasta_file"]
            output_dir = item["output_dir"]
            log_file = item["log_file"]
            return_code = process.poll()

            if return_code is None:
                if time.time() - item["start_time"] > timeout:
                    process.kill()
                    process.wait()
                    (output_dir / "0.a3m").unlink(missing_ok=True)
                    if log_file is not None:
                        log_file.close()
                    logging.error(f"[TIMEOUT] {fasta_file.name} 处理超时")
                    failed.append(fasta_file.name)
                else:
                    still_running.append(item)
                continue

            process.wait()
            if log_file is not None:
                log_file.close()
            result_file = output_dir / "0.a3m"
            has_result = return_code == 0 and has_alignment(fasta_file, result_file)
            if return_code == 0 and has_result:
                logging.info(f"[DONE] {fasta_file.name} 完成")
                successful.append(output_dir)
            else:
                result_file.unlink(missing_ok=True)
                try:
                    log_tail = (output_dir / "msa.log").read_text(encoding="utf-8")[-300:] if log_file else ""
                except Exception:
                    log_tail = ""
                missing = " 0.a3m is missing or does not match the input sequence." if return_code == 0 else ""
                logging.error(f"[ERROR] {fasta_file.name} 失败: code={return_code}.{missing} {log_tail}")
                failed.append(fasta_file.name)

        active = still_running
        if active:
            time.sleep(0.1)

    return successful, failed


def run_msa_parallel(
    fasta_files: List[Path],
    save_dir: Path,
    n_cpu: int = 1,
    timeout: int = 3600,
    split_depth: int = 2,
    *,
    protenix: str = DEFAULT_PROTENIX,
    combined_log: bool = False,
    strict: bool = False,
) -> List[Path]:
    """并行运行MSA任务"""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    logging.info("=" * 50)
    logging.info("阶段1: 收集所有MSA任务...")
    all_tasks = []
    mapping_rows: List[Tuple[str, str]] = []
    used_output_dirs: set[Path] = set()

    for fasta_file in fasta_files:
        if not fasta_file.exists():
            logging.warning(f"文件不存在: {fasta_file}")
            continue
        tasks = collect_msa_tasks(
            fasta_file,
            save_dir,
            split_depth=split_depth,
            used_output_dirs=used_output_dirs,
            mappings=mapping_rows
        )
        all_tasks.extend(tasks)

    if not all_tasks:
        logging.error("没有有效的MSA任务")
        if strict:
            raise RuntimeError("No MSA jobs found")
        return []

    map_file = save_dir / "hash_dir_map.tsv"
    write_hash_dir_map(map_file, mapping_rows)
    logging.info(f"写入映射文件: {map_file}")

    pending_tasks, existing_tasks = split_existing_tasks(all_tasks)
    logging.info(f"共收集到 {len(all_tasks)} 个MSA任务")
    logging.info(f"已存在结果任务: {len(existing_tasks)}，待执行任务: {len(pending_tasks)}")
    logging.info("=" * 50)
    if not pending_tasks:
        logging.info("所有任务已有结果，无需并行执行")
        return [out_dir for _, out_dir in existing_tasks]

    worker_count = min(max(1, n_cpu), len(pending_tasks))
    logging.info(f"阶段2: 使用 {worker_count} 个并发任务槽并行处理...")
    logging.info("注意: protenix msa 主要调用远程 MMseqs2 服务, 本地 CPU 不一定满载")

    successful = [out_dir for _, out_dir in existing_tasks]
    new_successful, failed = run_msa_subprocess_pool(
        pending_tasks,
        max_workers=worker_count,
        timeout=timeout,
        protenix=protenix,
        combined_log=combined_log,
    )
    successful.extend(new_successful)

    # 清理临时文件
    temp_dir = save_dir / "_temp_split"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
        logging.info(f"清理临时目录: {temp_dir}")

    logging.info("=" * 50)
    logging.info(f"处理完成: 成功 {len(successful)}/{len(all_tasks)}")
    if failed:
        logging.warning(f"失败任务数: {len(failed)}")
        if strict:
            raise RuntimeError(f"MSA failed for {len(failed)} of {len(all_tasks)} jobs")

    return successful


def run_query_target_msa(query: Path, target: Path, output: Path, *, managed: bool = False, **options) -> None:
    records = []
    for role, path in (("query", query), ("target", target)):
        first = len(records)
        for record in SeqIO.parse(path, "fasta"):
            sequence = str(record.seq).upper()
            if not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWYX]+", sequence):
                raise ValueError(f"{role} {path}: record {record.id!r} must be an ungapped protein sequence")
            records.append((role, record.id, sequence))
        if len(records) == first:
            raise ValueError(f"{role} {path} does not contain any FASTA records")

    if managed and len(records) == 2:
        register_pair(output.parent, (records[0][2], records[1][2]))
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".msa-inputs-", dir=output) as temporary:
        files_by_sequence = {}
        for _, record_id, sequence in records:
            if sequence not in files_by_sequence:
                fasta = Path(temporary) / f"{len(files_by_sequence) + 1}.fasta"
                write_single_fasta(record_id, sequence, fasta)
                files_by_sequence[sequence] = fasta
        run_msa_parallel(list(files_by_sequence.values()), output, strict=True, **options)

    alignment_dirs = read_hash_dir_map(output)
    for role, record_id, sequence in records:
        logging.info("%s %s -> %s", role, record_id, alignment_dirs[md5_str(sequence)] / "0.a3m")


def main():
    parser = argparse.ArgumentParser(prog="main.py msa", description='并行MSA处理工具（Protenix）')
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('-i', '--input', type=Path, help='输入的 FASTA/CSV 文件或目录')
    inputs.add_argument('-q', '--query', type=Path, help='query FASTA，须与 -t 一同使用')
    parser.add_argument('-t', '--target', type=Path, help='target FASTA，须与 -q 一同使用')
    add_output_arguments(parser, '直接写入 MSA 的目录')
    parser.add_argument('-n', '--cpu', type=int, default=4,
                       help='并发任务数 (默认: 4)')
    parser.add_argument('--timeout', type=int, default=3600,
                       help='单个任务超时时间（秒）(默认: 3600)')
    parser.add_argument('--depth', type=int, default=2,
                       help='统一hash分片深度 (默认: 2)')
    parser.add_argument('--protenix', help='Path to the Protenix executable')
    parser.add_argument('--combined-log', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--strict', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--managed', action='store_true', help=argparse.SUPPRESS)

    args = parser.parse_args()
    if (args.query is None) != (args.target is None):
        parser.error("-q and -t must be used together")
    if args.cpu < 1 or args.timeout < 1:
        parser.error("--cpu and --timeout must be positive")
    if args.result_dir is not None:
        return run_individual_stage("msa", sys.argv[1:])

    setup_logging()

    start_time = time.time()
    requested = args.protenix or os.environ.get("STRUCTPPI_PROTENIX")
    protenix = shutil.which(requested or "protenix")
    if requested is not None and protenix is None:
        parser.exit(1, f"msa: cannot execute {requested}\n")
    if protenix is None:
        protenix = DEFAULT_PROTENIX
    options = dict(
        n_cpu=args.cpu, timeout=args.timeout, split_depth=args.depth,
        protenix=str(Path(protenix).resolve()), combined_log=args.combined_log,
    )
    try:
        if args.query is not None:
            run_query_target_msa(args.query, args.target, args.output, managed=args.managed, **options)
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
    elapsed = time.time() - start_time

    logging.info(f"总计耗时: {elapsed:.1f}秒")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
