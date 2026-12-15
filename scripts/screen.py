"""Rank candidates by a selected model's ipTM and optionally rerun the top K."""

import argparse
import json
import math
import time
from copy import copy
from pathlib import Path

if __package__:
    from . import cli_options as cli, config, simplefold2_runner as sf, simplefold2_screen
    from .bench_batch import run_predictions
    from .case_pipeline import run_cases
    from .gpu_schedule import device_groups
    from .msa_cache import find_cached_alignments
    from .infer_cuda import check_sharded_backends
    from .pair_batch import Pair, export_pair, pair_plan, record_plan, run_pairs
    from .run_report import predictions, write_table
    from .utils import file_sha256, protein_records, sha256_str, write_json
    from .workflow import managed_path, pair_identity, result_directory
else:
    import cli_options as cli
    import config
    import simplefold2_runner as sf
    import simplefold2_screen
    from bench_batch import run_predictions
    from case_pipeline import run_cases
    from gpu_schedule import device_groups
    from msa_cache import find_cached_alignments
    from infer_cuda import check_sharded_backends
    from pair_batch import Pair, export_pair, pair_plan, record_plan, run_pairs
    from run_report import predictions, write_table
    from utils import file_sha256, protein_records, sha256_str, write_json
    from workflow import managed_path, pair_identity, result_directory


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
        run_cases(root, refs, tasks, jobs, options, score, fail, prepare=None, predict_cases=run_predictions,
                  label="Screen")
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
    checkpoint = config.checkpoint_name(args.model, args)
    by_name = {row["pair"]: row for row in rows}
    for row in rows:
        row.update(model=args.model, seed=args.seed, checkpoint=checkpoint)
        row["canonical_pair"] = row["pair"]
        row["inference"] = "computed" if row["pair"] in missing else "reused"
    for name, (canonical, (query, target)) in aliases.items():
        rows.append({**by_name[canonical], "pair": name, "query": query[0], "target": target[0],
                     "selected": 0, "inference": "alias"})
    report = managed_path(root, "screen.tsv")
    write_table(report, ("rank", "pair", "query", "target", "iptm", "selected", "status",
                         "reason", "structure", "canonical_pair", "inference", "model", "seed", "checkpoint"), rows)
    print(f"Scored {len(scored)}/{len(pairs)} unique pairs; selected {len(selected)}. Report: {report}", flush=True)
    elapsed = time.monotonic() - started
    devices = sum(len(group) if group else 1 for group in args.device_groups)
    if args.model == config.SIMPLEFOLD2 and not args.device.startswith("cuda"):
        devices = 0
    metrics = dict(
        model=args.model, checkpoint=checkpoint, seed=args.seed,
        records=len(rows), unique_pairs=len(pairs), selected=len(selected), scored=len(scored),
        reused=len(pairs) - len(missing), screen_seconds=elapsed, devices=devices,
        screen_complete=not failed and complete, refine_models=config.selected_models(args.refine_model or []),
        af_requested=bool(args.refine_model),  # Retain the 0.8 report field.
    )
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
    parser = argparse.ArgumentParser(prog="structppi screen", description="按 ipTM 初筛，可选取前 K 对进行复筛")
    cli.add_pair_inputs(parser)
    cli.add_result_dir(parser)
    parser.add_argument("--model", type=config.model_name, choices=tuple(config.MODELS), metavar="MODEL",
                        default=config.DEFAULT_SCREEN_MODEL, help=f"选择一个初筛模型，默认 %(default)s。可选 {', '.join(config.MODELS)}")
    parser.add_argument("--seed", type=cli.seed_value, metavar="N", help="初筛种子，省略时使用模型默认值")
    parser.add_argument("--top-k", type=cli.positive_int, metavar="K", help="导出排名前 K 的配对")
    refine = parser.add_argument_group("复筛")
    refine.add_argument("--refine-model", "--af-model", type=config.model_name, choices=(*config.MODELS, "all"),
                        action="extend", nargs="+", metavar="MODEL", help="复筛模型，可指定多个或使用 all")
    refine.add_argument("--refine-seed", "--af-seed", action="extend", nargs="+", type=cli.seed_value, metavar="N",
                        help="一个或多个复筛种子")
    cli.add_msa_options(parser)
    cli.add_execution(parser)
    cli.add_scoring(parser)
    args = cli.parse_prediction_args(parser, argv)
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
        interpreter = sf.predictor_python(args) if args.model == config.SIMPLEFOLD2 else None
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
