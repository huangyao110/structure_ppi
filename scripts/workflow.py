"""Run the MSA, CUDA inference, and scoring stages in one result directory."""

import argparse
import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import cli_options as cli, config
    from .gpu_schedule import device_groups
    from .progress import InferenceProgress, console
    from .run_report import EVENT_PREFIX, RunReport, predictions
else:
    import cli_options as cli
    import config
    from gpu_schedule import device_groups
    from progress import InferenceProgress, console
    from run_report import EVENT_PREFIX, RunReport, predictions


STAGE_SCRIPTS = {"msa": "msa.py", "trim": "trim_disorder.py", "infer": "infer_cuda.py", "score": "calc_ipsae.py"}
SCRIPT_DIR = Path(__file__).resolve().parent
PARTIAL_INFERENCE = 3


def add_output_arguments(parser: argparse.ArgumentParser, output_help: str) -> None:
    outputs = parser.add_mutually_exclusive_group(required=True)
    outputs.add_argument("--result-dir", type=Path, metavar="DIR", help="与其他步骤共用的结果目录")
    outputs.add_argument("-o", "--output", type=Path, help=output_help)


def trim_options(args: argparse.Namespace, *, use_local_msa=False) -> list[str] | None:
    if not args.trim_disorder:
        return None
    options = ["-q", str(args.query.expanduser().resolve()), "-t", str(args.target.expanduser().resolve())]
    if not use_local_msa and getattr(args, "msa_dir", None):
        options.extend(["--msa-dir", str(args.msa_dir)])
    return options


def pair_identity(chains: tuple[str, str]) -> dict[str, str]:
    return complex_identity(chains)


def complex_identity(chains: tuple[str, ...]) -> dict[str, str]:
    roles = ("query", "target") if len(chains) == 2 else tuple(f"chain_{i}" for i in range(1, len(chains) + 1))
    return {role: hashlib.sha256(seq.encode("ascii")).hexdigest() for role, seq in zip(roles, chains)}


def register_pair(root: Path, chains: tuple[str, str]) -> None:
    register_inputs(root, pair_identity(chains))


def register_inputs(root: Path, current: dict[str, str]) -> None:
    manifest = managed_path(root, config.INPUTS_FILENAME)
    if manifest.exists():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(previous, dict):
            raise ValueError(f"Invalid input record: {manifest}")
    else:
        legacy_fasta = managed_path(root, Path(config.RESULT_DIRS["msa"]) / config.LEGACY_MSA_INPUT)
        predictions = managed_path(root, config.RESULT_DIRS["infer"])
        if legacy_fasta.is_file():
            from Bio import SeqIO

            sequences = [str(record.seq).upper() for record in SeqIO.parse(legacy_fasta, "fasta")]
            if len(sequences) not in (1, 2):
                raise ValueError(f"Invalid input record: {legacy_fasta}")
            previous = pair_identity((sequences[0], sequences[-1]))
        elif predictions.is_dir() and any(path.is_dir() and not path.name.startswith(".") for path in predictions.iterdir()):
            raise ValueError(f"{root} contains predictions without a query/target record. Use a new --result-dir for inference.")
        else:
            previous = current

    if current.keys() != previous.keys():
        raise ValueError(f"Input chain set changed in {root}. Use a new --result-dir.")
    changed = [role for role in current if current[role] != previous[role]]
    if changed:
        raise ValueError(f"Input changed in {root}: {', '.join(changed)}. Use a new --result-dir.")
    if not manifest.exists():
        with TemporaryDirectory(prefix=".inputs-", dir=root) as temporary:
            staged = Path(temporary) / manifest.name
            staged.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
            staged.replace(manifest)


@contextmanager
def result_directory(path: Path):
    root = path.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another workflow is using {root}") from exc
        try:
            yield root
        finally:
            # A concurrent fork can temporarily keep a duplicate open until exec.
            fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def managed_path(root: Path, name: str | Path) -> Path:
    path = root / name
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError(f"Expected a regular path inside {root}: {path}")
    return path


def stage_arguments(stage: str, root: Path, args: list[str]) -> list[str]:
    output = managed_path(root, config.RESULT_DIRS[stage])
    if stage == "msa":
        return [*args, "--output", str(output), "--combined-log", "--managed-root", str(root)]
    if stage in ("trim", "infer"):
        has_msa = any(option.partition("=")[0] in ("--msa-dir", "-a3m", "--no-msa") for option in args)
        msa = [] if has_msa else ["--msa-dir", str(managed_path(root, config.RESULT_DIRS["msa"]))]
        return [*msa, *args, "--output", str(output), "--managed-root", str(root)]
    return [
        "--input", str(managed_path(root, config.RESULT_DIRS["infer"])), *args,
        "--output", str(managed_path(root, output / config.SCORES_FILENAME)), "--details-dir", str(output), "--strict",
    ]


def run_stage(stage: str, root: Path, args: list[str], skip_reason: str | None = None,
              report: RunReport | None = None, *, scoring=None) -> int:
    code, _ = run_logged_stage(stage, root, args, skip_reason=skip_reason, report=report, scoring=scoring)
    return code


def run_logged_stage(stage: str, root: Path, args: list[str], *, log_root: Path | None = None,
                     skip_reason: str | None = None, report: RunReport | None = None,
                     scoring=None, on_msa=None, current_jobs=False, progress=None, batch=False) -> tuple[int, str]:
    log_path = managed_path(log_root or root, config.STAGE_LOG_PATTERN.format(stage=stage))
    console(f"[{stage}] Logging to {log_path}", detail=batch)
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        if log.tell():
            print(file=log)
        started = time.monotonic()
        print(f"structppi_tools {stage}\nStart time: {datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z}", file=log)
        code = 1
        status = "FAILED"
        reason = ""
        scored_rows = None
        if report and skip_reason is None:
            report.begin(stage)
        try:
            options = stage_arguments(stage, root, args)
            events = (report and stage in ("score", "infer")) or on_msa or (progress and progress.active)
            if events:
                options.append("--report-events")
            print(f"Options in effect:\n  {shlex.join(options)}\nWorking directory: {Path.cwd()}\n", file=log, flush=True)
            if skip_reason is not None:
                print(skip_reason, file=log)
                status = "SKIPPED"
                code = 0
            else:
                def receive(line):
                    nonlocal scored_rows, reason
                    if events and line.startswith(EVENT_PREFIX):
                        payload = line[len(EVENT_PREFIX):]
                        if stage == "infer":
                            row = report.inference_event(payload) if report else json.loads(payload)
                            if progress:
                                progress.event(row)
                            if scoring and row["status"] == "ready":
                                scoring.submit(root / config.RESULT_DIRS["infer"] / row["job"])
                        elif stage == "score":
                            scored_rows = json.loads(payload)["scores"]
                        elif on_msa:
                            on_msa(json.loads(payload)["alignments"])
                        return
                    print(line, file=log)
                    if line.startswith(f"{stage}:"):
                        reason = line.strip()
                    if line.startswith((f"{stage}:", "Running ", "Reused ", "Wrote ")):
                        console(line, detail=(batch or stage == "infer") and not line.startswith(f"{stage}:"))

                if stage == "score":
                    if __package__:
                        from .calc_ipsae import main as score_main
                    else:
                        from calc_ipsae import main as score_main
                    if scoring:
                        print(f"Submitted during inference: {len(scoring.pending)}. Elapsed time covers finalization.", file=log)
                    requested = report.rows if report and (scoring or current_jobs) else None
                    returncode = score_main(options, pool=scoring, emit=receive, requested=requested)
                else:
                    command = [sys.executable, "-u", str(SCRIPT_DIR / STAGE_SCRIPTS[stage]), *options]
                    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          text=True, errors="replace") as process:
                        for line in process.stdout:
                            receive(line.rstrip("\n"))
                        returncode = process.wait()
                code = returncode if returncode >= 0 else 128 - returncode
                if stage == "score" and report and code == 0 and scored_rows is None:
                    reason = "score: Missing completion record from the scoring process"
                    print(reason, file=log)
                    code = 1
                if stage == "infer" and code == PARTIAL_INFERENCE:
                    status = "PARTIAL"
                else:
                    status = "OK" if code == 0 else "FAILED"
        except KeyboardInterrupt:
            status = "INTERRUPTED"
            code = 130
        except (OSError, ValueError) as exc:
            reason = str(exc)
            print(f"Error: {exc}", file=log)
        finally:
            elapsed = time.monotonic() - started
            exit_code = "-" if status == "SKIPPED" else code
            print(
                f"\nStatus: {status}\nExit code: {exit_code}\nElapsed time: {elapsed:.2f} s\n"
                f"End time: {datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z}",
                file=log,
            )
    if code and not reason:
        reason = f"{stage} exited with code {code} ({log_path.name})"
    if report and skip_reason is None:
        report.finish(stage, code, reason, scored_rows)
    console(f"[{stage}] {status}", detail=batch and status == "OK")
    return code, reason


def run_inference(root: Path, args: list[str], trim: list[str] | None, skip_reason: str | None = None,
                  report: RunReport | None = None, *, scoring=None, job_count=0) -> int:
    if trim is not None:
        code = run_stage("trim", root, trim, skip_reason, report)
        if code:
            run_stage("infer", root, args, f"The trim step exited with code {code}.")
            return code
    total = len(report.rows) if report else job_count
    with InferenceProgress(total, disabled=skip_reason is not None) as progress:
        return run_logged_stage("infer", root, args, skip_reason=skip_reason, report=report,
                                scoring=scoring, progress=progress)[0]


def run_individual_stage(stage: str, args: list[str], trim: list[str] | None = None, *, job_count=0) -> int:
    parser = argparse.ArgumentParser(prog=f"structppi {stage}", add_help=False, allow_abbrev=False)
    parser.add_argument("--result-dir", type=Path, required=True)
    options, forwarded = parser.parse_known_args(args)
    try:
        with result_directory(options.result_dir) as root:
            if stage == "infer":
                return run_inference(root, forwarded, trim, job_count=job_count)
            report = RunReport.load(root) if stage == "score" else None
            code = run_stage(stage, root, forwarded, report=report)
            if report:
                report.announce()
            return code
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{stage}: {exc}\n")


def main(argv=None) -> int:
    if __package__:
        from .calc_ipsae import ScorePool
        from .infer_cuda import check_sharded_backends
        from .utils import protein_records
    else:
        from calc_ipsae import ScorePool
        from infer_cuda import check_sharded_backends
        from utils import protein_records

    parser = argparse.ArgumentParser(prog="structppi run", description="预测单对或批量复合物并计算界面评分")
    cli.add_pair_inputs(parser)
    cli.add_result_dir(parser, required=False)
    cli.add_models(parser, required=True)
    cli.add_seeds(parser)
    parser.add_argument("--dry-run", action="store_true", help="只统计序列、配对和预测任务数")
    cli.add_msa_options(parser)
    cli.add_crop_options(parser.add_argument_group("末端裁剪"))
    cli.add_execution(parser)
    cli.add_scoring(parser)
    args = cli.parse_prediction_args(parser, argv)
    if args.no_msa and args.msa_server:
        parser.error("--no-msa conflicts with --msa-server")
    if args.no_msa:
        args.msa_offline = True
    if args.result_dir is None and not args.dry_run:
        parser.error("--result-dir is required to run the workflow")

    try:
        query, target = (args.query.expanduser().resolve(), args.target.expanduser().resolve())
        queries, targets = protein_records(query), protein_records(target)
        jobs = list(predictions(args.model, args.seed))
        args.device_groups = device_groups(args, {job.model for job in jobs})
        pairs = len(queries) * len(targets)
        unique = len({seq for _, seq in queries + targets})
        model_count = len({job.model for job in jobs})
        distinct = len({s for _, s in queries}) * len({s for _, s in targets})
        print(f"Plan: {len(queries)} query records x {len(targets)} target records = {pairs} pairs, "
              f"{unique} unique sequences, {model_count} model(s), {len(jobs) // model_count} seed(s) per model, "
              f"{distinct * len(jobs)} predictions. Unique ordered pairs: {distinct}.", flush=True)
        if args.dry_run:
            return 0
        if args.gpus_per_fold > 1:
            check_sharded_backends({job.model for job in jobs}, args.cuda_dir)
        if pairs != 1:
            if __package__:
                from .pair_batch import pair_plan, run_pairs, record_plan
            else:
                from pair_batch import pair_plan, run_pairs, record_plan
            with result_directory(args.result_dir) as root:
                settings = {"mode": "run", "trim": args.trim_disorder}
                if args.no_msa:
                    settings["msa"] = False
                record_plan(root, queries, targets, settings)
                candidates, _ = pair_plan(root, queries, targets)
                return run_pairs(root, candidates, jobs, args)
        with result_directory(args.result_dir) as root:
            if (root / "pair_plan.json").exists():
                raise ValueError("Batch result directory cannot be used for a single-pair run")
            register_pair(root, (queries[0][1], targets[0][1]))
            report = RunReport.start(root, queries[0][0], targets[0][0], args.trim_disorder, jobs)
            inputs = ["--query", str(query), "--target", str(target)]
            msa = [*inputs, "--cpu", str(args.msa_cpu), "--timeout", str(args.msa_timeout)]
            if args.msa_dir is not None:
                msa.extend(["--msa-dir", str(args.msa_dir.expanduser().resolve())])
            if args.msa_offline:
                msa.append("--msa-offline")
            if args.msa_server is not None:
                msa.extend(["--msa-server", args.msa_server])
            infer = [*inputs, "--report-partial", *cli.inference_options(args)]
            trim = trim_options(args, use_local_msa=True)
            score = ["--pae-cutoff", str(args.pae_cutoff), "--dist-cutoff", str(args.dist_cutoff),
                     "--score-workers", str(args.score_workers)]

            msa_code = 0
            if not args.no_msa or trim is not None:
                msa_code = run_stage("msa", root, msa, report=report)
            if msa_code:
                reason = f"The msa step exited with code {msa_code}."
                run_inference(root, infer, trim, skip_reason=reason)
                run_stage("score", root, score, skip_reason=reason)
                report.announce()
                return msa_code

            details = managed_path(root, config.RESULT_DIRS["score"])
            with ScorePool(args.score_workers, args.pae_cutoff, args.dist_cutoff, details) as scoring:
                infer_code = run_inference(root, infer, trim, report=report, scoring=scoring)
                can_score = infer_code in (0, PARTIAL_INFERENCE)
                score_code = run_stage("score", root, score, skip_reason=None if can_score else
                                       f"The infer step exited with code {infer_code} without results to score.",
                                       report=report, scoring=scoring)
            report.announce()
            if infer_code == PARTIAL_INFERENCE:
                return 1
            return infer_code or score_code
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"run: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
