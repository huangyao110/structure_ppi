"""Run the MSA, CUDA inference, and scoring stages in one result directory."""

import argparse
import fcntl
import os
import shlex
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


STAGE_SCRIPTS = {"msa": "msa.py", "infer": "infer_cuda.py", "score": "calc_ipsae.py"}
SCRIPT_DIR = Path(__file__).resolve().parent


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
        yield root
    finally:
        os.close(descriptor)


def managed_path(root: Path, name: str) -> Path:
    path = root / name
    if path.resolve() != path:
        raise ValueError(f"Expected a regular result path, got a symlink: {path}")
    return path


def stage_arguments(stage: str, root: Path, args: list[str]) -> list[str]:
    output = managed_path(root, stage)
    if stage == "msa":
        return [*args, "--output", str(output), "--combined-log", "--strict"]
    if stage == "infer":
        return ["--msa-dir", str(managed_path(root, "msa")), *args, "--output", str(output)]
    return [
        "--input", str(managed_path(root, "infer")), *args,
        "--output", str(managed_path(root, "score/scores.csv")), "--details-dir", str(output), "--strict",
    ]


def run_stage(stage: str, root: Path, args: list[str], skip_reason: str | None = None) -> int:
    log_path = managed_path(root, f"{stage}.log")
    print(f"[{stage}] Logging to {log_path}", flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        if log.tell():
            print(file=log)
        started = time.monotonic()
        print(f"structppi_tools {stage}\nStart time: {datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z}", file=log)
        code = 1
        status = "FAILED"
        try:
            options = stage_arguments(stage, root, args)
            print(f"Options in effect:\n  {shlex.join(options)}\nWorking directory: {Path.cwd()}\n", file=log, flush=True)
            if skip_reason is not None:
                print(skip_reason, file=log)
                status = "SKIPPED"
                code = 0
            else:
                command = [sys.executable, "-u", str(SCRIPT_DIR / STAGE_SCRIPTS[stage]), *options]
                completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                code = completed.returncode if completed.returncode >= 0 else 128 - completed.returncode
                status = "OK" if code == 0 else "FAILED"
        except KeyboardInterrupt:
            status = "INTERRUPTED"
            code = 130
        except (OSError, ValueError) as exc:
            print(f"Error: {exc}", file=log)
        finally:
            elapsed = time.monotonic() - started
            exit_code = "-" if status == "SKIPPED" else code
            print(
                f"\nStatus: {status}\nExit code: {exit_code}\nElapsed time: {elapsed:.2f} s\n"
                f"End time: {datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z}",
                file=log,
            )
    print(f"[{stage}] {status}", flush=True)
    return code


def run_individual_stage(stage: str, args: list[str]) -> int:
    parser = argparse.ArgumentParser(prog=f"main.py {stage}", add_help=False, allow_abbrev=False)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("-o", "--output")
    options, forwarded = parser.parse_known_args(args)
    if options.output is not None:
        parser.error("--result-dir determines the stage output path; omit --output")
    try:
        with result_directory(options.result_dir) as root:
            return run_stage(stage, root, forwarded)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{stage}: {exc}\n")


def main() -> int:
    if __package__:
        from .infer_cuda import MODELS, read_chain
    else:
        from infer_cuda import MODELS, read_chain

    parser = argparse.ArgumentParser(prog="main.py run", description=__doc__)
    parser.add_argument("-q", "--query", type=Path, required=True)
    parser.add_argument("-t", "--target", type=Path, required=True)
    parser.add_argument("-o", "--output", "--result-dir", dest="result_dir", type=Path, required=True)
    parser.add_argument("--model", choices=(*MODELS, "all"), action="append", required=True)
    parser.add_argument("--cuda-dir", type=Path, help="Directory with the built colabfold-cuda executables")
    parser.add_argument("--weights-dir", type=Path, help="Override the colabfold-cuda weights cache")
    parser.add_argument("--protenix", help="Path to the Protenix executable")
    parser.add_argument("--msa-cpu", type=int, default=4, help="Concurrent MSA jobs (default: 4)")
    parser.add_argument("--msa-timeout", type=int, default=3600, help="MSA timeout per job in seconds (default: 3600)")
    parser.add_argument("--pae-cutoff", type=float, default=10, help="ipSAE PAE cutoff (default: 10)")
    parser.add_argument("--dist-cutoff", type=float, default=10, help="ipSAE distance cutoff (default: 10)")
    args = parser.parse_args()
    if args.msa_cpu < 1 or args.msa_timeout < 1:
        parser.error("--msa-cpu and --msa-timeout must be positive")

    try:
        query, target = (args.query.expanduser().resolve(), args.target.expanduser().resolve())
        chains = (read_chain(query), read_chain(target))
        with result_directory(args.result_dir) as root:
            msa_dir = managed_path(root, "msa")
            msa_dir.mkdir(exist_ok=True)
            msa_input = managed_path(root, "msa/query_target.fasta")
            msa_contents = "".join(f">chain_{index}\n{chain}\n" for index, chain in enumerate(dict.fromkeys(chains), 1))
            if msa_input.exists():
                if msa_input.read_text(encoding="utf-8") != msa_contents:
                    raise FileExistsError(f"MSA input in {root} belongs to a different protein pair")
            else:
                with msa_input.open("x", encoding="utf-8") as handle:
                    handle.write(msa_contents)

            msa = ["--input", str(msa_input), "--cpu", str(args.msa_cpu), "--timeout", str(args.msa_timeout)]
            if args.protenix is not None:
                msa.extend(["--protenix", args.protenix])
            infer = ["--query", str(query), "--target", str(target)]
            for model in args.model:
                infer.extend(["--model", model])
            for flag, path in (("--cuda-dir", args.cuda_dir), ("--weights-dir", args.weights_dir)):
                if path is not None:
                    infer.extend([flag, str(path.expanduser().resolve())])
            score = ["--pae-cutoff", str(args.pae_cutoff), "--dist-cutoff", str(args.dist_cutoff)]

            failed_stage = None
            code = 0
            for stage, options in (("msa", msa), ("infer", infer), ("score", score)):
                if failed_stage is None:
                    code = run_stage(stage, root, options)
                    if code:
                        failed_stage = stage
                else:
                    run_stage(stage, root, options, skip_reason=f"The {failed_stage} step exited with code {code}.")
            return code
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"run: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
