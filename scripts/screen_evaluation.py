"""Compare a completed screen with independent labels or a complete direct AF run."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

if __package__:
    from .utils import write_json
    from .workflow import positive_int
else:
    from utils import write_json
    from workflow import positive_int


def read_table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def labelled_metrics(path, candidates, chosen):
    labels = {}
    for row in read_table(path):
        name = row["pair"]
        if name in labels or row["label"] not in ("0", "1"):
            raise ValueError(f"Expected one binary label per unique pair: {name}")
        labels[name] = int(row["label"])
    if labels.keys() != candidates:
        raise ValueError("Labels must cover every canonical pair exactly once, including rejected pairs")
    positives = sum(labels.values())
    hits = sum(labels[name] for name in chosen)
    return dict(positives=positives, retained=hits, missed=positives - hits,
                recall_at_k=hits / positives if positives else None, precision_at_k=hits / len(chosen))


def af_results(root, expected):
    """Require complete, comparable seed sets before computing any top-K agreement."""
    scores = defaultdict(lambda: defaultdict(list))
    jobs = defaultdict(set)
    provenance = {}
    for row in read_table(root / "pair_tasks.tsv"):
        name, model = row["pair"], row["model"]
        key = (model, row["seed"], row["pae_cutoff"], row["dist_cutoff"], row["mode"])
        if row["status"] != "ok" or key in jobs[name] or not math.isfinite(float(row["ipsae"])):
            raise ValueError(f"Incomplete, duplicate or invalid AF result for {name}")
        scores[model][name].append(float(row["ipsae"]))
        jobs[name].add(key)
        metadata = read_json(root / Path(row["structure"]).parent / "prediction.json")
        provenance[name, key] = {field: metadata[field] for field in (
            "inputs", "parameters", "alignments", "checkpoint", "binary", "binary_mtime_ns", "weights")}
    if jobs.keys() != expected or len({frozenset(v) for v in jobs.values()}) != 1:
        raise ValueError(f"Incomplete AF coverage or inconsistent model/seed settings in {root}")
    return scores, provenance


def evaluate(root, *, labels=None, baseline=None, k=None):
    plan = read_json(root / "pair_plan.json")
    metrics = read_json(root / "screen_metrics.json")
    if not metrics["screen_complete"]:
        raise ValueError("Cannot evaluate an incomplete ranking")
    ranked = [r for r in read_table(root / "screen.tsv") if r["canonical_pair"] == r["pair"]]
    names = [row["pair"] for row in ranked]
    candidates = set(names)
    if (len(candidates) != len(names) or len(names) != metrics["unique_pairs"]
            or any(r["status"] != "scored" or int(r["rank"]) != i for i, r in enumerate(ranked, 1))):
        raise ValueError("Invalid ranking or missing unique pairs")
    k = k or metrics["selected"]
    if not 1 <= k <= len(names):
        raise ValueError("Specify --top-k between 1 and the number of unique pairs")
    selected = set(names[:k])
    result = dict(unique_pairs=len(names), k=k, screen=metrics)
    if labels:
        result["labels"] = labelled_metrics(labels, candidates, selected)
    if baseline:
        direct_plan = read_json(baseline / "pair_plan.json")
        if (direct_plan["settings"]["mode"] != "run"
                or any(plan[key] != direct_plan[key] for key in ("queries", "targets"))):
            raise ValueError("Direct AF baseline must use the same ordered input records")
        models, jobs = af_results(baseline, candidates)
        agreement = {}
        for model, scores in models.items():
            best = sorted(scores, key=lambda name: (-median(scores[name]), name))[:k]
            agreement[model] = len(selected.intersection(best)) / k
        result["af_top_k_overlap"] = agreement
        direct = read_json(baseline / "batch_metrics.json")
        result["direct"] = direct
        if not metrics["complete"] or not metrics["af_requested"] or k != metrics["selected"]:
            result["cost_comparison_unavailable"] = "Need completed AF reruns at the evaluated K"
        else:
            _, reruns = af_results(root, selected)
            batch = read_json(root / "batch_metrics.json")
            if {key: job for key, job in jobs.items() if key[0] in selected} != reruns:
                result["cost_comparison_unavailable"] = "Different AF configuration"
            elif direct["reused"] or metrics["reused"] or batch["reused"]:
                result["cost_comparison_unavailable"] = "Reused predictions, use fresh output directories"
            elif not metrics["allocated_gpu_hours"]:
                result["cost_comparison_unavailable"] = "No GPU allocation recorded"
            else:
                result["wall_speedup"] = direct["wall_seconds"] / metrics["wall_seconds"]
                result["gpu_hours_saved"] = direct["allocated_gpu_hours"] - metrics["allocated_gpu_hours"]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="structppi evaluate-screen", description=__doc__)
    parser.add_argument("-i", "--input", type=Path, required=True, help="Completed screen directory")
    parser.add_argument("--labels", type=Path, help="TSV with pair and label (0/1) for every canonical pair")
    parser.add_argument("--baseline", type=Path, help="Direct multi-record run covering all candidates")
    parser.add_argument("--top-k", type=positive_int, help="Re-evaluate at K without running inference")
    parser.add_argument("-o", "--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args(argv)
    if not args.labels and not args.baseline:
        parser.error("Specify --labels, --baseline or both")
    try:
        report = evaluate(args.input, labels=args.labels, baseline=args.baseline, k=args.top_k)
        if args.output:
            write_json(args.output, report)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.exit(1, f"evaluate-screen: {exc}\n")
    return 0
