"""Rank two-chain candidates before running the existing AF-like workflow."""

import argparse
import heapq
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from .gpu_schedule import add_gpu_arguments, device_groups, dispatch, gpu_run
    from .msa_cache import find_cached_alignments
    from . import config
    from .infer_cuda import check_sharded_backends
    from .pair_batch import export_pair, pair_plan, record_plan, run_pairs
    from .prediction_io import file_identity, structure_positions
    from .run_report import predictions, write_table
    from .utils import file_sha256, protein_records, sha256_str, write_json
    from .workflow import managed_path, nonnegative_float, positive_int, result_directory, seed_value
else:
    from gpu_schedule import add_gpu_arguments, device_groups, dispatch, gpu_run
    from msa_cache import find_cached_alignments
    import config
    from infer_cuda import check_sharded_backends
    from pair_batch import export_pair, pair_plan, record_plan, run_pairs
    from prediction_io import file_identity, structure_positions
    from run_report import predictions, write_table
    from utils import file_sha256, protein_records, sha256_str, write_json
    from workflow import managed_path, nonnegative_float, positive_int, result_directory, seed_value


def protein_chain(chain_id, sequence, alignment):
    chain = {"molecule_type": "protein", "chain_ids": [chain_id], "sequence": sequence}
    if alignment is not None:
        chain["main_msa_file_paths"] = str(alignment.resolve())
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
    shortlist = {row["pair"]: pairs[row["pair"]] for row in selected}
    if not args.af_model:
        for name, pair in shortlist.items():
            export_pair(root, Path("selected") / name, pair)
        return 0
    jobs = list(predictions(args.af_model, args.af_seed))
    return run_pairs(root, shortlist, jobs, args, selected=True)


def verified_score(root, directory, name, pair, seed):
    folder = managed_path(root, directory / name)
    structure, score = read_score(directory, name, seed)
    confidence = structure.with_name(f"{name}_seed_{seed}_confidences.json")
    digests = {p.name: file_sha256(managed_path(root, p)) for p in (structure, confidence)}
    marker = managed_path(folder, ".verified.json")
    if marker.exists():
        if json.loads(marker.read_text()) != digests:
            raise ValueError("SimpleFold2 output checksum mismatch")
    else:
        structure_positions(structure, tuple(seq for _, seq in pair))
        write_json(marker, digests)
    return dict(pair=name, query=pair[0][0], target=pair[1][0], status="scored", iptm=score,
                structure=structure.relative_to(root))


def recover_scores(root, output, pairs, seed):
    # Also recover completed candidates if the coordinator died before writing screen.tsv.
    recovered = {}
    for path in sorted(output.rglob("pair_*/seed_*/*_confidences.json")):
        name = path.parent.parent.name
        if name not in pairs:
            continue
        try:
            recovered[name] = verified_score(root, path.parents[2], name, pairs[name], seed)
        except (OSError, ValueError):
            continue
    return recovered


def predict_shard(output, pairs, alignments, interpreter, args, checkpoints, devices, cancelled,
                  *, seeds, msa_mode, write_pae):
    inputs = output / "queries.json"
    queries = {}
    for name, pair in pairs.items():
        # Two crops can have the same sequence but different aligned homologs.
        paths = alignments[name] or (None, None)
        chains = [protein_chain(cid, seq, path)
                  for cid, (_, seq), path in zip(("A", "B"), pair, paths, strict=True)]
        queries[name] = {"chains": chains}
    inputs.write_text(json.dumps({"queries": queries}, indent=2) + "\n", encoding="utf-8")
    backend = Path(__file__).with_name("simplefold2_backend.py")
    command = [interpreter, str(backend), args.sampler, "predict", "--input", str(inputs),
               "--out", str(output), "--model", checkpoints[0], "--backend", "torch",
               "--device", args.device, "--msa-mode", msa_mode,
               "--seeds", ",".join(map(str, seeds)), "--confidence", "--quiet"]
    if write_pae:
        command.append("--write-pae")
    if checkpoints[1]:
        command.extend(["--confidence-model", checkpoints[1]])
    if args.offload_plm:
        command.append("--offload-plm")
    if args.cache_dir:
        command.extend(["--cache-dir", str(args.cache_dir.expanduser().resolve())])
    log = output / "predict.log"
    print(f"SimpleFold2 predicting {len(pairs)} pairs. Progress log: {log}", flush=True)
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


def predict_missing(output, pairs, alignments, interpreter, args, *, seeds, msa_mode, write_pae=False):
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
        return predict_shard(folder, shard, alignments, interpreter, args, checkpoints, group, cancelled,
                             seeds=seeds, msa_mode=msa_mode, write_pae=write_pae)

    codes = list(dispatch(devices[:count], zip(folders, shards), run))

    return locations, codes


def screen(root, pairs, aliases, alignments, interpreter, args):
    started = time.monotonic()
    write_json(managed_path(root, "screen_metrics.json"), dict(complete=False, screen_complete=False))
    output = managed_path(root, "simplefold2")
    resume = output.exists()
    output.mkdir(exist_ok=True)
    completed = recover_scores(root, output, pairs, args.seed) if resume else {}
    missing = {k: v for k, v in pairs.items() if k not in completed}
    codes, failed = [], []
    if missing:
        attempt = output
        if resume:
            attempt = output / f"retry_{time.time_ns()}"
            attempt.mkdir()
        paths = {name: [alignments.get(seq) for _, seq in pair] for name, pair in missing.items()}
        locations, codes = predict_missing(attempt, missing, paths, interpreter, args, seeds=[args.seed],
                                           msa_mode="auto" if args.msa_dir else "single")
    for name, (query, target) in missing.items():
        row = {"pair": name, "query": query[0], "target": target[0]}
        try:
            completed[name] = verified_score(root, locations[name], name, pairs[name], args.seed)
        except (OSError, ValueError) as exc:
            failed.append({**row, "status": "failed", "reason": str(exc)})
    scored = list(completed.values())
    scored.sort(key=lambda row: (-row["iptm"], row["pair"]))
    selected = scored[:args.top_k] if args.top_k is not None and not failed and not any(codes) else []
    shortlist = {row["pair"] for row in selected}
    for rank, row in enumerate(scored, 1):
        row.update(rank=rank, selected=int(row["pair"] in shortlist))
    rows = scored + failed
    by_name = {row["pair"]: row for row in rows}
    for row in rows:
        row["canonical_pair"] = row["pair"]
        row["inference"] = "computed" if row["pair"] in missing else "reused"
    for name, (canonical, (query, target)) in aliases.items():
        rows.append({**by_name[canonical], "pair": name, "query": query[0], "target": target[0],
                     "selected": 0, "inference": "alias"})
    report = managed_path(root, "screen.tsv")
    write_table(report, ("rank", "pair", "query", "target", "iptm", "selected", "status",
                         "reason", "structure", "canonical_pair", "inference"), rows)
    print(f"Scored {len(scored)}/{len(pairs)} unique pairs; selected {len(selected)}. Report: {report}", flush=True)
    elapsed = time.monotonic() - started
    devices = sum(len(group) if group else 1 for group in args.device_groups) if args.device.startswith("cuda") else 0
    metrics = dict(records=len(rows), unique_pairs=len(pairs), selected=len(selected), scored=len(scored),
                   reused=len(pairs) - len(missing), screen_seconds=elapsed, devices=devices,
                   screen_complete=not failed and not any(codes), af_requested=bool(args.af_model))
    code = 1
    try:
        if not metrics["screen_complete"]:
            raise RuntimeError(f"Incomplete SimpleFold2 results; retry in the same directory. See logs under {output}")
        code = run_selected(root, selected, pairs, args)
        return code
    finally:
        wall = time.monotonic() - started
        gpu_hours = elapsed * devices / 3600
        if metrics["screen_complete"] and args.af_model:
            batch = managed_path(root, "batch_metrics.json")
            if batch.is_file():
                gpu_hours += json.loads(batch.read_text())["allocated_gpu_hours"]
        metrics.update(wall_seconds=wall, allocated_gpu_hours=gpu_hours, complete=code == 0)
        write_json(managed_path(root, "screen_metrics.json"), metrics)


def add_predictor_arguments(parser):
    parser.add_argument("--sf-model", default="simplefold2_3b", help="Apple checkpoint name or absolute model directory")
    parser.add_argument("--simplefold2-python", default=os.environ.get("SIMPLEFOLD2_PYTHON", sys.executable),
                        help="Python from the environment where Apple SimpleFold2 is installed")
    parser.add_argument("--sampler", choices=("reference", "cuda-graph"), default="cuda-graph")
    parser.add_argument("--device", default="cuda", help="PyTorch device (such as cuda:0)")
    parser.add_argument("--screen-workers", type=positive_int, help="Maximum concurrent SimpleFold2 replicas")
    parser.add_argument("--offload-plm", action="store_true", help="Trade throughput for lower peak GPU memory")
    parser.add_argument("--cache-dir", type=Path, help="Apple SimpleFold2 weights cache")


def predictor_python(args, parser):
    if args.devices is not None and args.device not in ("cuda", "cuda:0"):
        parser.error("--devices runs each SimpleFold2 replica on its local cuda:0")
    if args.sampler == "cuda-graph" and not re.fullmatch(r"cuda(?::[0-9]+)?", args.device):
        parser.error("--sampler cuda-graph requires --device cuda or cuda:N")
    interpreter = shutil.which(os.path.expanduser(args.simplefold2_python))
    if not interpreter:
        parser.error(f"Cannot execute SimpleFold2 Python: {args.simplefold2_python}")
    return interpreter


def predictor_settings(args, interpreter):
    checkpoint = Path(args.sf_model).expanduser()
    cache = args.cache_dir or Path(os.environ.get("SIMPLEFOLD2_CACHE") or "~/.cache/simplefold2")
    settings = dict(model=args.sf_model, sampler=args.sampler,
                    cache=str(cache.expanduser().resolve()), device_type=args.device.split(":")[0],
                    interpreter=file_identity(Path(interpreter)),
                    backend=file_sha256(Path(__file__).with_name("simplefold2_backend.py")))
    if checkpoint.is_dir():
        settings["checkpoint"] = [file_identity(p) for p in sorted(checkpoint.iterdir())
                                  if p.suffix in (".safetensors", ".yaml", ".json")]
    return settings


def main(argv=None):
    parser = argparse.ArgumentParser(prog="structppi screen", description=__doc__)
    parser.add_argument("-q", "--query", type=Path, required=True)
    parser.add_argument("-t", "--target", type=Path, required=True)
    parser.add_argument("-o", "--result-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=positive_int, help="Export the top K pairs across both FASTAs")
    parser.add_argument("--af-model", choices=tuple(config.MODELS), action="append", help="Run this model on exported pairs")
    parser.add_argument("--af-seed", action="extend", nargs="+", type=seed_value, help="Seeds for AF reruns")
    parser.add_argument("--batch-size", type=positive_int, default=config.BENCH_BATCH_SIZE)
    parser.add_argument("--seed-batch-size", type=positive_int, default=config.SEED_BATCH_SIZE)
    parser.add_argument("--pae-cutoff", type=nonnegative_float, default=config.SCORE_PAE_CUTOFF)
    parser.add_argument("--dist-cutoff", type=nonnegative_float, default=config.SCORE_DISTANCE_CUTOFF)
    parser.add_argument("--msa-server", help="Use only this MSA server for AF reruns")
    parser.add_argument("--msa-timeout", type=positive_int, default=config.MSA_TIMEOUT)
    add_predictor_arguments(parser)
    add_gpu_arguments(parser)
    parser.add_argument("--msa-cpu", type=positive_int, default=config.MSA_WORKERS, help="Shared MSA concurrency for AF reruns")
    parser.add_argument("--score-workers", type=positive_int, default=config.SCORE_WORKERS, help="Shared AF scoring concurrency")
    parser.add_argument("--seed", type=seed_value, default=42)
    parser.add_argument("--msa-offline", action="store_true", help="Use cached alignments only, never submit missing sequences")
    parser.add_argument("--msa-dir", type=Path, help="Optional local structppi A3M cache")
    parser.add_argument("--cuda-dir", type=Path, help="colabfold-cuda executables for --af-model")
    parser.add_argument("--weights-dir", type=Path, help="colabfold-cuda weights cache for --af-model")
    args = parser.parse_args(argv)
    if args.af_model and args.top_k is None:
        parser.error("--af-model requires --top-k")
    if args.af_seed and not args.af_model:
        parser.error("--af-seed requires --af-model")
    if args.gpu_profile and not args.af_model:
        parser.error("screen uses --gpu-profile for the --af-model stage")
    interpreter = predictor_python(args, parser)
    try:
        args.device_groups = device_groups(args, args.af_model or [])
        if args.gpus_per_fold > 1:
            check_sharded_backends(args.af_model, args.cuda_dir)
        queries = protein_records(args.query.expanduser())
        targets = protein_records(args.target.expanduser())
        alignments = {}
        if args.msa_dir:
            msa_dir = args.msa_dir.expanduser()
            if not msa_dir.is_dir():
                raise ValueError(f"MSA directory does not exist: {msa_dir}")
            alignments = find_cached_alignments(msa_dir, (sequence for _, sequence in queries + targets))
        settings = dict(predictor_settings(args, interpreter), mode="screen", seed=args.seed, top_k=args.top_k,
                        alignments={sha256_str(seq): file_sha256(path) for seq, path in alignments.items()})
        with result_directory(args.result_dir) as root:
            record_plan(root, queries, targets, settings)
            pairs, aliases = pair_plan(root, queries, targets)
            return screen(root, pairs, aliases, alignments, interpreter, args)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"screen: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
