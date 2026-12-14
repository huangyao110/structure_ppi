"""Rank two-chain candidates before running the existing AF-like workflow."""

import argparse
import csv
import heapq
import json
import math
import os
import re
import shutil
import subprocess
import sys
from itertools import product
from pathlib import Path

if __package__:
    from .config import MODELS, MSA_WORKERS, SCORE_WORKERS
    from .gpu_schedule import add_gpu_arguments, device_groups, dispatch, gpu_run
    from .msa_cache import find_cached_alignments
    from .utils import protein_records
    from .workflow import managed_path, positive_int, result_directory, seed_value
else:
    from config import MODELS, MSA_WORKERS, SCORE_WORKERS
    from gpu_schedule import add_gpu_arguments, device_groups, dispatch, gpu_run
    from msa_cache import find_cached_alignments
    from utils import protein_records
    from workflow import managed_path, positive_int, result_directory, seed_value


def protein_chain(chain_id, sequence, alignments):
    chain = {"molecule_type": "protein", "chain_ids": [chain_id], "sequence": sequence}
    if sequence in alignments:
        chain["main_msa_file_paths"] = str(alignments[sequence].resolve())
    return chain


def read_score(output, name, seed):
    prefix = output / name / f"seed_{seed}" / f"{name}_seed_{seed}"
    structure = prefix.with_name(f"{prefix.name}_sample_0.cif")
    if not structure.is_file() or not structure.stat().st_size:
        raise ValueError("Missing structure")
    confidence = prefix.with_name(f"{prefix.name}_confidences.json")
    if not confidence.is_file():
        raise ValueError("Missing confidence score")
    summary = json.loads(confidence.read_text(encoding="utf-8"))
    score = summary.get("iptm") if isinstance(summary, dict) else None
    if not isinstance(score, (float, int)) or isinstance(score, bool) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Missing or invalid ipTM")
    return structure, score


def run_selected(root, selected, pairs, args):
    entrypoint = Path(__file__).resolve().parents[1] / "main.py"
    commands = []
    for row in selected:
        name = row["pair"]
        pair_dir = managed_path(root, Path("selected") / name)
        pair_dir.mkdir(parents=True)
        command = [sys.executable, str(entrypoint), "run", "--result-dir", str(pair_dir / "af")]
        for role, (identifier, sequence) in zip(("query", "target"), pairs[name]):
            fasta = pair_dir / f"{role}.fa"
            fasta.write_text(f">{identifier}\n{sequence}\n", encoding="utf-8")
            command.extend([f"--{role}", str(fasta)])
        if args.af_model:
            for model in args.af_model:
                command.extend(["--model", model])
            for flag, path in (("--msa-dir", args.msa_dir), ("--cuda-dir", args.cuda_dir),
                               ("--weights-dir", args.weights_dir)):
                if path is not None:
                    command.extend([flag, str(path.expanduser().resolve())])
            commands.append(command)
    if not commands:
        return 0
    groups = args.device_groups
    lanes = min(len(groups), len(commands), args.msa_cpu, args.score_workers)
    # A short shortlist can still use the remaining GPUs across independent AF models.
    pools = [None] if groups == (None,) else [
        tuple(device for group in groups[i::lanes] for device in group) for i in range(lanes)]

    def run(command, devices, cancelled):
        lane = pools.index(devices)
        msa_workers = args.msa_cpu // lanes + (lane < args.msa_cpu % lanes)
        score_workers = args.score_workers // lanes + (lane < args.score_workers % lanes)
        command = [*command, "--msa-cpu", str(msa_workers), "--score-workers", str(score_workers)]
        if devices:
            command.extend(["--devices", ",".join(map(str, range(len(devices)))),
                            "--gpus-per-fold", str(args.gpus_per_fold)])
        if args.gpu_profile:
            command.extend(["--gpu-profile", str(args.gpu_profile.expanduser().resolve())])
        return gpu_run(command, devices, cancelled).returncode

    codes = list(dispatch(pools, commands, run))
    return next((code for code in codes if code), 0)


def predict_shard(output, pairs, alignments, interpreter, args, checkpoints, devices, cancelled):
    inputs = output / "queries.json"
    queries = {
        name: {"chains": [protein_chain(chain_id, seq, alignments)
                          for chain_id, (_, seq) in zip(("A", "B"), pair)]}
        for name, pair in pairs.items()
    }
    inputs.write_text(json.dumps({"queries": queries}, indent=2) + "\n", encoding="utf-8")
    backend = Path(__file__).with_name("simplefold2_backend.py")
    command = [interpreter, str(backend), args.sampler, "predict", "--input", str(inputs),
               "--out", str(output), "--model", checkpoints[0], "--backend", "torch",
               "--device", args.device, "--msa-mode", "auto" if args.msa_dir else "single",
               "--seeds", str(args.seed), "--confidence", "--quiet"]
    if checkpoints[1]:
        command.extend(["--confidence-model", checkpoints[1]])
    if args.offload_plm:
        command.append("--offload-plm")
    if args.cache_dir:
        command.extend(["--cache-dir", str(args.cache_dir.expanduser().resolve())])
    log = output / "predict.log"
    print(f"Screening {len(pairs)} pairs. Progress log: {log}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(command) + "\n")
        if devices:
            stream.write(f"CUDA_VISIBLE_DEVICES={','.join(devices)}\n")
        stream.flush()
        try:
            return gpu_run(command, devices, cancelled, stdout=stream, stderr=subprocess.STDOUT).returncode
        except OSError as exc:
            print(f"Cannot start predictor: {exc}", file=stream)
            return 1


def offload_replica_limit(checkpoints):
    """Estimate a host-memory budget for the structure, confidence and two PLMs."""
    available = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) * 1024
    # The job can have a smaller cgroup-v2 allocation than the host.
    for record in Path("/proc/self/cgroup").read_text().splitlines():
        if record.startswith("0::"):
            mount = Path("/sys/fs/cgroup")
            group = mount / record[3:].lstrip("/")
            while group.is_relative_to(mount):
                limit = group / "memory.max"
                usage = group / "memory.current"
                if limit.is_file() and usage.is_file():
                    value = limit.read_text().strip()
                    if value != "max":
                        available = min(available, int(value) - int(usage.read_text()))
                group = group.parent
    checkpoint_bytes = sum(p.stat().st_size for folder in checkpoints for p in Path(folder).glob("*.safetensors"))
    # ESM-C 6B and E1 600M at two bytes per parameter, plus 25% for runtime buffers.
    budget = math.ceil(1.25 * (checkpoint_bytes + 6_600_000_000 * 2))
    return max(1, available // budget)


def screen(root, pairs, alignments, interpreter, args):
    output = managed_path(root, "simplefold2")
    output.mkdir()
    devices = (None,) if args.devices is None else tuple((d,) for group in args.device_groups for d in group)
    count = min(len(devices), len(pairs), args.screen_workers or len(devices))
    checkpoints = [args.sf_model, None]
    if count > 1:
        manifest = output / "checkpoints.json"
        backend = Path(__file__).with_name("simplefold2_backend.py")
        subprocess.run([interpreter, str(backend), "prepare", args.sf_model,
                        str(args.cache_dir.expanduser().resolve()) if args.cache_dir else "", str(manifest)], check=True)
        checkpoints = json.loads(manifest.read_text(encoding="utf-8"))
        if args.offload_plm:
            count = min(count, offload_replica_limit(checkpoints))
            print(f"Using {count} SimpleFold2 replica(s) with PLM offload", flush=True)
    shards = [{} for _ in range(count)]
    if count == 1:
        shards[0] = pairs
    else:
        loads = [(0, i) for i in range(count)]
        costs = {name: sum(len(seq) for _, seq in pair) ** 2 for name, pair in pairs.items()}
        for name in sorted(pairs, key=costs.get, reverse=True):
            work, i = loads[0]
            shards[i][name] = pairs[name]
            heapq.heapreplace(loads, (work + costs[name], i))
    folders = [output] if count == 1 else [output / f"shard_{i + 1:03d}" for i in range(count)]
    if count > 1:
        for folder in folders:
            folder.mkdir()
    locations = {name: folder for folder, shard in zip(folders, shards) for name in shard}

    def run(item, group, cancelled):
        folder, shard = item
        return predict_shard(folder, shard, alignments, interpreter, args, checkpoints, group, cancelled)

    codes = list(dispatch(devices[:count], zip(folders, shards), run))

    scored, failed = [], []
    for name, (query, target) in pairs.items():
        row = {"pair": name, "query": query[0], "target": target[0]}
        try:
            structure, score = read_score(locations[name], name, args.seed)
        except (OSError, ValueError) as exc:
            failed.append({**row, "status": "failed", "reason": str(exc)})
        else:
            scored.append({**row, "status": "scored", "iptm": score, "structure": structure.relative_to(root)})

    scored.sort(key=lambda row: (-row["iptm"], row["pair"]))
    selected = scored[:args.top_k] if args.top_k is not None and not failed and not any(codes) else []
    shortlist = {row["pair"] for row in selected}
    for rank, row in enumerate(scored, 1):
        row.update(rank=rank, selected=int(row["pair"] in shortlist))
    report = root / "screen.tsv"
    with report.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ("rank", "pair", "query", "target", "iptm", "selected", "status",
                                         "reason", "structure"), delimiter="\t")
        writer.writeheader()
        writer.writerows(scored + failed)
    print(f"Scored {len(scored)}/{len(pairs)}; selected {len(selected)}. Report: {report}", flush=True)
    if failed or any(codes):
        raise RuntimeError(f"Incomplete SimpleFold2 results; see predict.log under {output}")
    return run_selected(root, selected, pairs, args)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="structppi screen", description=__doc__)
    parser.add_argument("-q", "--query", type=Path, required=True)
    parser.add_argument("-t", "--target", type=Path, required=True)
    parser.add_argument("-o", "--result-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=positive_int, help="Export the top K pairs across both FASTAs")
    parser.add_argument("--af-model", choices=tuple(MODELS), action="append", help="Run this model on exported pairs")
    parser.add_argument("--sf-model", default="simplefold2_3b", help="Apple checkpoint name or absolute model directory")
    parser.add_argument("--simplefold2-python", default=os.environ.get("SIMPLEFOLD2_PYTHON", sys.executable),
                        help="Python from the environment where Apple SimpleFold2 is installed")
    parser.add_argument("--sampler", choices=("reference", "cuda-graph"), default="cuda-graph")
    parser.add_argument("--device", default="cuda", help="PyTorch device (such as cuda:0)")
    add_gpu_arguments(parser)
    parser.add_argument("--screen-workers", type=positive_int, help="Maximum concurrent SimpleFold2 replicas")
    parser.add_argument("--msa-cpu", type=positive_int, default=MSA_WORKERS, help="Shared MSA concurrency for AF reruns")
    parser.add_argument("--score-workers", type=positive_int, default=SCORE_WORKERS, help="Shared AF scoring concurrency")
    parser.add_argument("--seed", type=seed_value, default=42)
    parser.add_argument("--offload-plm", action="store_true", help="Trade throughput for lower peak GPU memory")
    parser.add_argument("--cache-dir", type=Path, help="Apple SimpleFold2 weights cache")
    parser.add_argument("--msa-dir", type=Path, help="Optional local structppi A3M cache")
    parser.add_argument("--cuda-dir", type=Path, help="colabfold-cuda executables for --af-model")
    parser.add_argument("--weights-dir", type=Path, help="colabfold-cuda weights cache for --af-model")
    args = parser.parse_args(argv)
    if args.devices is not None and args.device not in ("cuda", "cuda:0"):
        parser.error("--devices runs each SimpleFold2 replica on its local cuda:0")
    if args.af_model and args.top_k is None:
        parser.error("--af-model requires --top-k")
    if args.gpu_profile and not args.af_model:
        parser.error("screen uses --gpu-profile for the --af-model stage")
    if args.sampler == "cuda-graph" and not re.fullmatch(r"cuda(?::[0-9]+)?", args.device):
        parser.error("--sampler cuda-graph requires --device cuda or cuda:N")
    interpreter = shutil.which(os.path.expanduser(args.simplefold2_python))
    if not interpreter:
        parser.error(f"Cannot execute SimpleFold2 Python: {args.simplefold2_python}")
    try:
        args.device_groups = device_groups(args, args.af_model or [])
        queries = protein_records(args.query.expanduser())
        targets = protein_records(args.target.expanduser())
        alignments = {}
        if args.msa_dir:
            msa_dir = args.msa_dir.expanduser()
            if not msa_dir.is_dir():
                raise ValueError(f"MSA directory does not exist: {msa_dir}")
            alignments = find_cached_alignments(msa_dir, (sequence for _, sequence in queries + targets))
        pairs = {f"pair_{index:09d}": pair for index, pair in enumerate(product(queries, targets), 1)}
        with result_directory(args.result_dir) as root:
            for name in ("simplefold2", "screen.tsv", "selected"):
                if managed_path(root, name).exists():
                    raise ValueError(f"{root / name} already exists. Choose a new --result-dir.")
            return screen(root, pairs, alignments, interpreter, args)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"screen: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
