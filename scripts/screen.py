"""Rank candidates by a selected model's ipTM and optionally rerun the top K."""

import argparse
import json
import math
import time
from copy import copy
from pathlib import Path

if __package__:
    from . import config, simplefold2_runner as sf, simplefold2_screen
    from .bench_batch import run_predictions
    from .case_pipeline import run_cases
    from .gpu_schedule import add_gpu_arguments, device_groups
    from .msa_cache import find_cached_alignments
    from .infer_cuda import check_sharded_backends
    from .pair_batch import Pair, export_pair, pair_plan, record_plan, run_pairs
    from .run_report import predictions, write_table
    from .utils import file_sha256, protein_records, sha256_str, write_json
    from .workflow import add_backend_arguments, parse_model_arguments, managed_path, nonnegative_float, pair_identity, positive_int, result_directory, seed_value
else:
    import config
    import simplefold2_runner as sf
    import simplefold2_screen
    from bench_batch import run_predictions
    from case_pipeline import run_cases
    from gpu_schedule import add_gpu_arguments, device_groups
    from msa_cache import find_cached_alignments
    from infer_cuda import check_sharded_backends
    from pair_batch import Pair, export_pair, pair_plan, record_plan, run_pairs
    from run_report import predictions, write_table
    from utils import file_sha256, protein_records, sha256_str, write_json
    from workflow import add_backend_arguments, parse_model_arguments, managed_path, nonnegative_float, pair_identity, positive_int, result_directory, seed_value


def run_selected(root, selected, pairs, args):
    shortlist = {row["pair"]: pairs[row["pair"]] for row in selected}
    if not args.refine_model:
        for name, pair in shortlist.items():
            export_pair(root, Path("selected") / name, pair)
        return 0
    jobs = list(predictions(args.refine_model, args.refine_seed))
    return run_pairs(root, shortlist, jobs, args, selected=True)


def rank_predictions(root, pairs, alignments, args):
    """Read ipTM directly from validated predictions, without starting the interface scorer."""
    options = copy(args)
    options.gpus_per_fold = 1
    options.device_groups = device_groups(options, [args.model])
    jobs = list(predictions([args.model], [args.seed]))
    refs, tasks = {}, {}
    for name, pair in pairs.items():
        path = Path(name)
        sequences = tuple(seq for _, seq in pair)
        row = dict(status="pending", stage="infer")
        tasks[path] = [row]
        paths = []
        if args.msa_dir and not args.no_msa:
            if not all(seq in alignments for seq in sequences):
                row.update(status="failed", stage="msa", reason="Incomplete cached alignments for this pair")
                continue
            paths = [alignments[seq] for seq in sequences]
        refs[path] = Pair(sequences, Path("ranking") / name, pair_identity(sequences), a3ms=paths)

    def fail(entries, stage, reason):
        entries[0].update(status="failed", stage=stage, reason=str(reason))

    def score(path, cancelled):
        row = tasks[path][0]
        try:
            summary = managed_path(root, row["prediction"]).with_name(config.CONFIDENCE_SUMMARY_FILENAME)
            value = json.loads(summary.read_text())["iptm"]
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Missing or invalid ipTM")
            row.update(status="scored", iptm=value)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            fail([row], "score", exc)

    if refs:
        run_cases(root, refs, tasks, jobs, options, score, fail, prepare=None, predict_cases=run_predictions)
    scored, failed, fresh = [], [], set()
    for path, (task,) in tasks.items():
        query, target = pairs[path.name]
        row = dict(pair=path.name, query=query[0], target=target[0], status=task["status"])
        if task.get("inference") != "reused":
            fresh.add(path.name)
        if task["status"] == "scored":
            scored.append(dict(row, iptm=task["iptm"], structure=task["prediction"]))
        else:
            failed.append(dict(row, reason=task.get("reason", "Incomplete prediction")))
    return scored, failed, fresh, True


def screen(root, pairs, aliases, alignments, interpreter, args):
    started = time.monotonic()
    write_json(managed_path(root, "screen_metrics.json"), dict(complete=False, screen_complete=False))
    if args.model == config.SIMPLEFOLD2:
        scored, failed, missing, complete = simplefold2_screen.rank(root, pairs, alignments, interpreter, args)
    else:
        scored, failed, missing, complete = rank_predictions(root, pairs, alignments, args)
    scored.sort(key=lambda row: (-row["iptm"], row["pair"]))
    selected = scored[:args.top_k] if args.top_k is not None and not failed and complete else []
    shortlist = {row["pair"] for row in selected}
    for rank, row in enumerate(scored, 1):
        row.update(rank=rank, selected=int(row["pair"] in shortlist))
    rows = scored + failed
    by_name = {row["pair"]: row for row in rows}
    for row in rows:
        row.update(model=args.model, seed=args.seed)
        row["canonical_pair"] = row["pair"]
        row["inference"] = "computed" if row["pair"] in missing else "reused"
    for name, (canonical, (query, target)) in aliases.items():
        rows.append({**by_name[canonical], "pair": name, "query": query[0], "target": target[0],
                     "selected": 0, "inference": "alias"})
    report = managed_path(root, "screen.tsv")
    write_table(report, ("rank", "pair", "query", "target", "iptm", "selected", "status",
                         "reason", "structure", "canonical_pair", "inference", "model", "seed"), rows)
    print(f"Scored {len(scored)}/{len(pairs)} unique pairs; selected {len(selected)}. Report: {report}", flush=True)
    elapsed = time.monotonic() - started
    devices = sum(len(group) if group else 1 for group in args.device_groups)
    if args.model == config.SIMPLEFOLD2 and not args.device.startswith("cuda"):
        devices = 0
    metrics = dict(model=args.model, seed=args.seed, records=len(rows), unique_pairs=len(pairs), selected=len(selected), scored=len(scored),
                   reused=len(pairs) - len(missing), screen_seconds=elapsed, devices=devices,
                   screen_complete=not failed and complete, refine_models=config.selected_models(args.refine_model or []),
                   af_requested=bool(args.refine_model))  # Retain the 0.8 report field.
    code = 1
    try:
        if not metrics["screen_complete"]:
            raise RuntimeError(f"Incomplete {args.model} results. See {report} and retry in the same directory.")
        code = run_selected(root, selected, pairs, args)
        return code
    finally:
        wall = time.monotonic() - started
        gpu_hours = elapsed * devices / 3600
        if metrics["screen_complete"] and args.refine_model:
            batch = managed_path(root, "batch_metrics.json")
            if batch.is_file():
                gpu_hours += json.loads(batch.read_text())["allocated_gpu_hours"]
        metrics.update(wall_seconds=wall, allocated_gpu_hours=gpu_hours, complete=code == 0)
        write_json(managed_path(root, "screen_metrics.json"), metrics)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="structppi screen", description=__doc__)
    parser.add_argument("-q", "--query", type=Path, required=True)
    parser.add_argument("-t", "--target", type=Path, required=True)
    parser.add_argument("-o", "--result-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=positive_int, help="Export the top K pairs across both FASTAs")
    parser.add_argument("--model", type=config.model_name, choices=tuple(config.MODELS), default=config.DEFAULT_SCREEN_MODEL,
                        help="Ranking model (default: %(default)s)")
    parser.add_argument("--refine-model", "--af-model", type=config.model_name, choices=(*config.MODELS, "all"),
                        action="append", help="Predict and score selected pairs with this model (repeatable)")
    parser.add_argument("--refine-seed", "--af-seed", action="extend", nargs="+", type=seed_value,
                        help="Seeds for the selected pairs")
    parser.add_argument("--no-msa", action="store_true", help="Use sequences only for both stages")
    parser.add_argument("--batch-size", type=positive_int, default=config.BENCH_BATCH_SIZE)
    parser.add_argument("--seed-batch-size", type=positive_int, default=config.SEED_BATCH_SIZE)
    parser.add_argument("--pae-cutoff", type=nonnegative_float, default=config.SCORE_PAE_CUTOFF)
    parser.add_argument("--dist-cutoff", type=nonnegative_float, default=config.SCORE_DISTANCE_CUTOFF)
    parser.add_argument("--msa-server", help="Use only this MSA server for selected pairs")
    parser.add_argument("--msa-timeout", type=positive_int, default=config.MSA_TIMEOUT)
    add_backend_arguments(parser)
    add_gpu_arguments(parser)
    parser.add_argument("--msa-cpu", type=positive_int, default=config.MSA_WORKERS, help="Shared MSA concurrency for selected pairs")
    parser.add_argument("--score-workers", type=positive_int, default=config.SCORE_WORKERS, help="Shared scoring concurrency")
    parser.add_argument("--seed", type=seed_value)
    parser.add_argument("--msa-offline", action="store_true", help="Use cached alignments only, never submit missing sequences")
    parser.add_argument("--msa-dir", type=Path, help="Optional local structppi A3M cache")
    parser.add_argument("--cuda-dir", type=Path, help="colabfold-cuda executables for model inference")
    parser.add_argument("--weights-dir", type=Path, help="colabfold-cuda weights cache for model inference")
    args = parse_model_arguments(parser, argv)
    if args.seed is None:
        args.seed = config.MODELS[args.model].inference_defaults["seed"]
    if args.refine_model and args.top_k is None:
        parser.error("--refine-model/--af-model requires --top-k")
    if args.refine_seed and not args.refine_model:
        parser.error("--refine-seed requires --refine-model")
    if args.gpu_profile and not args.refine_model and args.model == config.SIMPLEFOLD2:
        parser.error("--gpu-profile requires the standard prediction queue")
    if args.no_msa and args.msa_server:
        parser.error("--no-msa conflicts with --msa-server")
    try:
        interpreter = sf.predictor_python(args) if args.model == config.SIMPLEFOLD2 else None
        refiners = config.selected_models(args.refine_model or [])
        args.device_groups = device_groups(args, refiners)
        if args.gpus_per_fold > 1:
            check_sharded_backends(refiners, args.cuda_dir)
        queries = protein_records(args.query.expanduser())
        targets = protein_records(args.target.expanduser())
        alignments = {}
        if args.msa_dir and not args.no_msa:
            msa_dir = args.msa_dir.expanduser()
            if not msa_dir.is_dir():
                raise ValueError(f"MSA directory does not exist: {msa_dir}")
            alignments = find_cached_alignments(msa_dir, (sequence for _, sequence in queries + targets))
        settings = sf.predictor_settings(args, interpreter) if interpreter else dict(model=args.model)
        settings.update(mode="screen", seed=args.seed, top_k=args.top_k,
                        alignments={sha256_str(seq): file_sha256(path) for seq, path in alignments.items()})
        with result_directory(args.result_dir) as root:
            record_plan(root, queries, targets, settings)
            pairs, aliases = pair_plan(root, queries, targets)
            return screen(root, pairs, aliases, alignments, interpreter, args)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"screen: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
