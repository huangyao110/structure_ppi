"""Score labelled protein pairs in a table or benchmark structures against PDB/mmCIF references."""

import argparse
import io
import json
import logging
import math
import shlex
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from threading import Lock
from typing import TextIO

if __package__:
    from . import bench_pairs, config
    from .case_pipeline import prepare_msa, run_cases
    from .gpu_schedule import add_gpu_arguments, device_groups
    from .bench_batch import run_predictions
    from .infer_cuda import check_sharded_backends
    from .run_report import predictions, write_table
    from .utils import file_sha256, scoring_environment
    from .workflow import (add_backend_arguments, parse_model_arguments, add_score_workers, add_seed_argument, add_seed_batch_size, complex_identity,
                           managed_path, register_inputs, result_directory)
else:
    import bench_pairs
    import config
    from case_pipeline import prepare_msa, run_cases
    from gpu_schedule import add_gpu_arguments, device_groups
    from bench_batch import run_predictions
    from infer_cuda import check_sharded_backends
    from run_report import predictions, write_table
    from utils import file_sha256, scoring_environment
    from workflow import (add_backend_arguments, parse_model_arguments, add_score_workers, add_seed_argument, add_seed_batch_size, complex_identity,
                           managed_path, register_inputs, result_directory)


METRICS = ("DockQ", "fnat", "iRMSD", "LRMSD")
FIELDS = ("reference", "reference_sha256", "n_chains", "chains", "sequence_sources", "chain1", "chain2",
          "sequence1_source", "sequence2_source", "model", "seed", "status", "stage", "inference", "n_interfaces",
          *METRICS, "chain_map", "model_chain1", "model_chain2", "prediction", "reason")
INTERFACE_FIELDS = ("reference", "model", "seed", "chain1", "chain2", "model_chain1", "model_chain2", *METRICS)


def reference_files(path: Path) -> list[Path]:
    path = path.expanduser().absolute()
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in config.BENCH_STRUCTURE_SUFFIXES)
        if files:
            return files
        raise ValueError(f"No PDB or mmCIF files in {path}")
    if not path.is_file() or path.suffix.lower() not in config.BENCH_STRUCTURE_SUFFIXES:
        raise ValueError(f"Expected a PDB/mmCIF file or directory: {path}")
    return [path]


def dockq_executable(requested: Path | None) -> str:
    local = Path(sys.executable).parent / "DockQ"
    candidate = requested.expanduser() if requested else local
    binary = shutil.which(str(candidate)) if requested or local.is_file() else shutil.which("DockQ")
    hint = ("Install the benchmark extra in Python 3.11/3.12 with python -m pip install '.[bench]', "
            "or specify a working DockQ 2 executable with --dockq-bin.")
    if not binary:
        raise ValueError(f"DockQ executable not found. {hint}")
    binary = str(Path(binary).absolute())
    probe = subprocess.run([binary, "--help"], capture_output=True, text=True, errors="replace",
                           env=scoring_environment())
    if probe.returncode or "--json" not in probe.stdout:
        diagnostics = (probe.stderr.strip() or probe.stdout.strip()).splitlines()
        detail = diagnostics[-1] if diagnostics else "missing --json support"
        raise ValueError(f"DockQ preflight failed for {binary}: {detail}. {hint}")
    return binary


def dockq_score(binary: str, predicted: Path, native: Path, reference, log: TextIO) -> tuple[dict, list[dict]]:
    labels = reference.labels
    options = []
    if all(len(label) == 1 for label in labels):
        fixed = "".join(label for label, seq in zip(labels, reference.sequences) if reference.sequences.count(seq) == 1)
        # DockQ optimizes equivalent copies together across the complete complex.
        if len(fixed) == len(labels):
            options = ["--mapping", f"{fixed}:{fixed}"]
        elif fixed:
            options = ["--mapping", f"{fixed}*:{fixed}*"]
        else:
            options = ["--mapping", ":" + "".join(labels)]
    with TemporaryDirectory(prefix=".dockq-", dir=native.parent) as temporary:
        out = Path(temporary) / "score.json"
        command = [binary, str(predicted), str(native), *options, "--n_cpu", "1",
                   "--short", "--json", str(out)]
        print(f"\n{datetime.now().astimezone().isoformat()}  {shlex.join(command)}", file=log, flush=True)
        proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                              env=scoring_environment())
        print(proc.stdout, f"Exit code: {proc.returncode}", sep="\n", file=log, flush=True)
        if proc.returncode or not out.is_file():
            detail = proc.stdout.strip().splitlines()
            raise ValueError(detail[-1] if detail else f"DockQ returned {proc.returncode} without a result")
        result = json.loads(out.read_text(encoding="utf-8"))
    if not isinstance(result, dict) or not isinstance(result.get("best_mapping"), dict) or not isinstance(result.get("best_result"), dict):
        raise ValueError("Invalid DockQ JSON: missing chain mapping or interface results")
    mapping = result["best_mapping"]
    if set(mapping) != set(labels) or len(set(mapping.values())) != len(labels):
        raise ValueError("DockQ did not map all the protein chains in the complex")
    authors = {mapping[label]: author for label, author in zip(labels, reference.chains)}
    interfaces = []
    for interface in result["best_result"].values():
        metrics = {key: float(interface[key]) for key in METRICS}
        if not all(math.isfinite(value) for value in metrics.values()) or not 0 <= metrics["DockQ"] <= 1:
            raise ValueError("DockQ produced invalid interface metrics")
        first, second = interface["chain1"], interface["chain2"]
        interfaces.append(dict(chain1=authors[first], chain2=authors[second], model_chain1=first,
                               model_chain2=second, **metrics))
    score = float(result["GlobalDockQ"])
    if not interfaces or not 0 <= score <= 1:
        raise ValueError("DockQ did not return a valid global score over native interfaces")
    chain_map = {author: model for model, author in authors.items()}
    summary = dict(DockQ=score, n_interfaces=len(interfaces), chain_map=json.dumps(chain_map, ensure_ascii=False))
    if len(labels) == 2:
        summary.update({k: interfaces[0][k] for k in METRICS[1:]},
                       model_chain1=mapping[labels[0]], model_chain2=mapping[labels[1]])
    return summary, interfaces


def fail(rows, stage, reason):
    for row in rows:
        row.update(stage=stage, status="failed", reason=str(reason))
    if rows:
        logging.error("%s [%s] %s", rows[0]["reference"], stage, reason)


def prepare_references(root, rows, chains):
    if __package__:
        from .bench_reference import extract_reference
    else:
        from bench_reference import extract_reference

    prepared = {}
    for path, entries in rows.items():
        try:
            digest = file_sha256(path)
            for row in entries:
                row["reference_sha256"] = digest
            ref, native = extract_reference(path, chains)
            case = managed_path(root, Path(config.BENCH_CASES_DIR) / path.name)
            with result_directory(case), TemporaryDirectory(prefix=".native-", dir=case) as temp:
                register_inputs(case, complex_identity(ref.sequences))
                staged = Path(temp)
                native.make_mmcif_document().write_file(str(staged / config.BENCH_NATIVE_FILENAME))
                if len(ref.chains) == 2:
                    for role, sequence in zip(("query", "target"), ref.sequences):
                        (staged / f"{role}.fa").write_text(f">{role}\n{sequence}\n", encoding="utf-8")
                else:
                    fasta = "".join(f">{label} {author}\n{seq}\n"
                                    for label, author, seq in zip(ref.labels, ref.chains, ref.sequences))
                    (staged / config.BENCH_CHAINS_FASTA).write_text(fasta, encoding="utf-8")
                for file in staged.iterdir():
                    file.replace(managed_path(case, file.name))
            for row in entries:
                row.update(stage="setup", n_chains=len(ref.chains), chains=json.dumps(ref.chains, ensure_ascii=False),
                           sequence_sources=json.dumps(ref.sources))
                if len(ref.chains) == 2:
                    row.update(chain1=ref.chains[0], chain2=ref.chains[1],
                               sequence1_source=ref.sources[0], sequence2_source=ref.sources[1])
            prepared[path] = ref
        except (OSError, ValueError, RuntimeError) as exc:
            fail(entries, "reference", exc)
    return prepared


def score_case(root, path, ref, entries, binary, log, log_lock, cancelled):
    """Serialize scores within one case lock, allowing independent cases to run concurrently."""
    details = []
    case_log = io.StringIO()
    ready = [row for row in entries if row["status"] == "predicted"]
    try:
        case = managed_path(root, Path(config.BENCH_CASES_DIR) / path.name)
        with result_directory(case):
            for row in ready:
                if cancelled.is_set():
                    break
                try:
                    row["stage"] = "dockq"
                    predicted = managed_path(root, row["prediction"])
                    metrics, interfaces = dockq_score(binary, predicted, case / config.BENCH_NATIVE_FILENAME, ref, case_log)
                    row.update(status="ok", **metrics)
                    source = {key: row[key] for key in ("reference", "model", "seed")}
                    details.extend({**source, **interface} for interface in interfaces)
                    logging.info("%s %s seed %d DockQ %.4f over %d interface(s)",
                                 path.name, row["model"], row["seed"], metrics["DockQ"], len(interfaces))
                except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                    fail([row], "dockq", exc)
    except (OSError, RuntimeError, ValueError) as exc:
        fail(ready, "dockq", exc)
    finally:
        with log_lock:
            log.write(case_log.getvalue())
            log.flush()
    return details


def run_pipeline(root, refs, rows, jobs, args, binary, interfaces):
    log_path = managed_path(root, config.STAGE_LOG_PATTERN.format(stage="dockq"))
    log_lock = Lock()
    with log_path.open("a", encoding="utf-8") as log:
        def score(path, cancelled):
            return score_case(root, path, refs[path], rows[path], binary, log, log_lock, cancelled)

        results = run_cases(root, refs, rows, jobs, args, score, fail,
                            prepare=None if getattr(args, "no_msa", False) else prepare_msa, predict_cases=run_predictions)
        for details in results.values():
            interfaces.extend(details)


def write_reports(root, rows, jobs, interfaces):
    write_table(managed_path(root, config.BENCH_RESULTS_FILENAME), FIELDS,
                (row for entries in rows.values() for row in entries))
    write_table(managed_path(root, config.BENCH_INTERFACES_FILENAME), INTERFACE_FIELDS, interfaces)
    common = {p for p, entries in rows.items() if all(row["status"] == "ok" for row in entries)}
    summary = []
    for index, job in enumerate(jobs):
        scores = [entries[index]["DockQ"] for entries in rows.values() if entries[index]["status"] == "ok"]
        shared = [rows[p][index]["DockQ"] for p in common]
        summary.append(dict(model=job.model, seed=job.seed, n_reference=len(rows), n_scored=len(scores),
                            mean_DockQ=mean(scores) if scores else "", n_common=len(shared),
                            mean_DockQ_common=mean(shared) if shared else ""))
    write_table(managed_path(root, config.BENCH_SUMMARY_FILENAME), summary[0].keys(), summary)


def benchmark(root, files, jobs, args):
    rows = {path: [dict(reference=path.name, model=job.model, seed=job.seed, status="pending", stage="reference")
                   for job in jobs] for path in files}
    interfaces = []
    try:
        write_reports(root, rows, jobs, interfaces)
        refs = prepare_references(root, rows, args.chains)
        if refs:
            binary = dockq_executable(args.dockq_bin)
            for path in refs:
                for row in rows[path]:
                    row["stage"] = "msa"
            run_pipeline(root, refs, rows, jobs, args, binary, interfaces)
    except (ImportError, OSError, ValueError, RuntimeError, KeyboardInterrupt) as exc:
        reason = ("Install the benchmark extra with python -m pip install '.[bench]'"
                  if isinstance(exc, ModuleNotFoundError) and exc.name == "gemmi" else str(exc) or "Interrupted")
        for entries in rows.values():
            for row in entries:
                if row["status"] in ("pending", "predicted"):
                    row.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", reason=reason)
        if isinstance(exc, KeyboardInterrupt):
            return 130
        logging.error("%s", reason)
    finally:
        write_reports(root, rows, jobs, interfaces)
    total = len(files) * len(jobs)
    ok = sum(row["status"] == "ok" for entries in rows.values() for row in entries)
    logging.info("Scored %d/%d predictions. Results: %s", ok, total, root / config.BENCH_RESULTS_FILENAME)
    return int(ok != total)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] in (["-h"], ["--help"]):
        print("用法   structppi bench [pairs|structure|screen] [选项]\n"
              "  pairs       按表格逐对评分，输出追加各模型分数的 TSV\n"
              "  structure   对参考 PDB/mmCIF 计算 DockQ\n"
              "  screen      使用标注或全量预测离线评估筛选结果\n\n"
              "省略模式时根据 -i 自动识别表格或结构。用 structppi bench <模式> --help 查看参数。")
        return 0
    mode = argv.pop(0) if argv and argv[0] in ("pairs", "structure", "screen") else None
    if mode == "screen":
        if __package__:
            from . import screen_evaluation
        else:
            import screen_evaluation
        return screen_evaluation.main(argv)
    descriptions = {
        "pairs": "对带标签的蛋白对评分，按原行序写入 TSV",
        "structure": "对 PDB/mmCIF 参考结构计算 DockQ",
        None: "可选模式有 pairs（带标签表格）、structure（DockQ）、screen（离线筛选评估）。"
              "省略模式时根据输入文件自动选择 pairs 或 structure。",
    }
    parser = argparse.ArgumentParser(prog="structppi bench" + (f" {mode}" if mode else ""), description=descriptions[mode])
    parser.add_argument("-i", "--input", type=Path, required=True,
                        help="三列表格 TSV/CSV/TXT，或参考 PDB/mmCIF 文件或目录")
    parser.add_argument("-o", "--output", "--result-dir", dest="result_dir", type=Path, required=True,
                        help="结果目录，表格模式也可直接指定输出 .tsv 文件")
    if mode != "pairs":
        parser.add_argument("--chains", nargs="+", metavar="ID", help="可选。仅评估指定的蛋白链，默认读取各文件的全部蛋白链")
    config.add_model_argument(parser, default=config.BENCH_DEFAULT_MODEL)
    add_backend_arguments(parser)
    add_seed_argument(parser)
    add_seed_batch_size(parser)
    add_gpu_arguments(parser)
    add_score_workers(parser)
    parser.add_argument("--batch-size", type=int, default=config.BENCH_BATCH_SIZE, metavar="N",
                        help="每个模型和种子一次最多提交多少个复合物，默认 %(default)s")
    msa = parser.add_mutually_exclusive_group()
    msa.add_argument("--msa", dest="use_msa", action="store_true", default=None,
                     help="获取并使用 MSA，允许联网补齐。参考结构模式默认开启，表格模式默认关闭")
    msa.add_argument("--no-msa", dest="use_msa", action="store_false", help="只将序列传给模型")
    parser.add_argument("--msa-offline", action="store_true", help="Use cached alignments only, never submit missing sequences")
    parser.add_argument("--msa-dir", type=Path, help="按序列复用 A3M，表格模式需加 --msa 才联网补齐")
    parser.add_argument("--msa-server", help="指定 ColabFold 兼容服务")
    parser.add_argument("--msa-cpu", type=int, default=config.MSA_WORKERS, help="并发 MSA 任务数")
    parser.add_argument("--msa-timeout", type=int, default=config.MSA_TIMEOUT, help="每条序列每个服务的超时秒数")
    parser.add_argument("--cuda-dir", type=Path, help="colabfold-cuda 可执行文件目录")
    parser.add_argument("--weights-dir", type=Path, help="推理模型的权重目录")
    if mode != "pairs":
        parser.add_argument("--dockq-bin", type=Path, help="DockQ 2 可执行文件路径，可来自独立环境")
    if mode != "structure":
        bench_pairs.add_arguments(parser)
    parser.set_defaults(chains=None, dockq_bin=None, fasta=None, trim_disorder=False, disopred_dir=None)
    args = parse_model_arguments(parser, argv)
    if args.chains and len(args.chains) < 2:
        parser.error("--chains requires at least two distinct chain IDs")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.msa_cpu < 1 or args.msa_timeout < 1:
        parser.error("--msa-cpu and --msa-timeout must be positive")
    if args.msa_dir:
        args.msa_dir = args.msa_dir.expanduser().resolve()
        if not args.msa_dir.is_dir():
            parser.error(f"MSA cache directory does not exist: {args.msa_dir}")
    try:
        table = args.input.suffix.lower() in bench_pairs.TABLE_SUFFIXES and not args.input.expanduser().is_dir()
        if mode == "structure" and table:
            parser.error("bench structure expects PDB/mmCIF files. Use bench pairs for a table.")
        if mode == "pairs" or (mode is None and table):
            return bench_pairs.benchmark(args, parser)
        if args.fasta or args.trim_disorder or args.disopred_dir:
            parser.error("FASTA IDs and --crop require a labelled table")
        args.no_msa = args.use_msa is False
        if args.no_msa and args.msa_server:
            parser.error("--no-msa conflicts with --msa-server")
        files = reference_files(args.input)
        jobs = list(predictions(args.model or [config.BENCH_DEFAULT_MODEL], args.seed))
        args.device_groups = device_groups(args, {job.model for job in jobs})
        if args.gpus_per_fold > 1:
            check_sharded_backends({job.model for job in jobs}, args.cuda_dir)
        with result_directory(args.result_dir) as root:
            log = managed_path(root, config.STAGE_LOG_PATTERN.format(stage="bench"))
            logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                                handlers=[logging.FileHandler(log, encoding="utf-8"), logging.StreamHandler()], force=True)
            logging.info("structppi %s bench: %d reference(s), %d prediction(s) per reference",
                         config.__version__, len(files), len(jobs))
            return benchmark(root, files, jobs, args)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"bench: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
