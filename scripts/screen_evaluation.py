"""Compare a completed screen with independent labels or a complete direct run."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

if __package__:
    from .pair_inputs import fasta_lookup, table_rows
    from .utils import sha256_str, write_json
    from .cli_options import positive_int
else:
    from pair_inputs import fasta_lookup, table_rows
    from utils import sha256_str, write_json
    from cli_options import positive_int


def read_table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def chain_index(records):
    # The first occurrence of each sequence defines its canonical ordinal.
    names, positions = defaultdict(set), {}
    for index, (name, digest) in enumerate(records):
        names[name].add(digest)
        positions.setdefault(digest, index)
    return names, positions


def label_map(path, plan, fasta):
    rows = table_rows(path, screen=True)
    if len(rows[0][1]) == 2:
        labels = {name: int(value) for _, (name, value) in rows}
        if len(labels) != len(rows):
            raise ValueError("Expected one binary label per unique pair")
        return labels
    indices = [chain_index(plan[role]) for role in ("queries", "targets")]
    lookup = fasta_lookup(fasta, rows) if fasta else None
    labels = {}
    for line, fields in rows:
        ids = []
        for value, (names, positions) in zip(fields[:2], indices, strict=True):
            if lookup is not None:
                if value not in lookup:
                    raise ValueError(f"{path}:{line}: missing FASTA ID {value!r}")
                digest = sha256_str(lookup[value])
            else:
                matches = set(names.get(value, ()))
                # Direct sequences and FASTA identifiers are both accepted.
                sequence = sha256_str(value.upper())
                if sequence in positions:
                    matches.add(sequence)
                if len(matches) > 1:
                    raise ValueError(f"{path}:{line}: ambiguous protein {value!r}, supply --fasta")
                digest = next(iter(matches), None)
            if digest not in positions:
                raise ValueError(f"{path}:{line}: protein {value!r} not found in the screen inputs")
            ids.append(positions[digest])
        name = f"pair_{ids[0] * len(plan['targets']) + ids[1] + 1:09d}"
        label = int(fields[2])
        if labels.setdefault(name, label) != label:
            raise ValueError(f"{path}:{line}: conflicting labels for {name}")
    return labels


def labelled_metrics(labels, candidates, chosen):
    if labels.keys() != candidates:
        raise ValueError("Labels must cover every canonical pair exactly once, including rejected pairs")
    positives = sum(labels.values())
    hits = sum(labels[name] for name in chosen)
    return dict(positives=positives, retained=hits, missed=positives - hits,
                recall_at_k=hits / positives if positives else None, precision_at_k=hits / len(chosen))


def prediction_results(root, expected):
    """Require complete, comparable seed sets before computing any top-K agreement."""
    scores = defaultdict(lambda: defaultdict(list))
    jobs = defaultdict(set)
    provenance = {}
    for row in read_table(root / "pair_tasks.tsv"):
        name, model = row["pair"], row["model"]
        key = (model, row["seed"], row["pae_cutoff"], row["dist_cutoff"], row["mode"])
        if row["status"] != "ok" or key in jobs[name] or not math.isfinite(float(row["ipsae"])):
            raise ValueError(f"Incomplete, duplicate or invalid {model} result for {name}")
        scores[model][name].append(float(row["ipsae"]))
        jobs[name].add(key)
        metadata = read_json(root / Path(row["structure"]).parent / "prediction.json")
        provenance[name, key] = {field: metadata[field] for field in (
            "inputs", "parameters", "alignments", "checkpoint", "binary", "binary_mtime_ns", "weights")}
        if "backend" in metadata:
            provenance[name, key]["backend"] = metadata["backend"]
    if jobs.keys() != expected or len({frozenset(v) for v in jobs.values()}) != 1:
        raise ValueError(f"Incomplete coverage or inconsistent model/seed settings in {root}")
    return scores, provenance


def evaluate(root, *, labels=None, baseline=None, k=None, fasta=None):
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
        result["labels"] = labelled_metrics(label_map(labels, plan, fasta), candidates, selected)
    if baseline:
        direct_plan = read_json(baseline / "pair_plan.json")
        if (direct_plan["settings"]["mode"] != "run"
                or any(plan[key] != direct_plan[key] for key in ("queries", "targets"))):
            raise ValueError("Direct baseline must use the same ordered input records")
        models, jobs = prediction_results(baseline, candidates)
        agreement = {}
        for model, scores in models.items():
            best = sorted(scores, key=lambda name: (-median(scores[name]), name))[:k]
            agreement[model] = len(selected.intersection(best)) / k
        result["top_k_overlap"] = agreement
        result["af_top_k_overlap"] = agreement  # Compatibility with 0.8 reports.
        direct = read_json(baseline / "batch_metrics.json")
        result["direct"] = direct
        refined = metrics.get("refine_models", metrics.get("af_requested"))
        if not metrics["complete"] or not refined or k != metrics["selected"]:
            result["cost_comparison_unavailable"] = "Need completed refinement at the evaluated K"
        else:
            _, reruns = prediction_results(root, selected)
            batch = read_json(root / "batch_metrics.json")
            if {key: job for key, job in jobs.items() if key[0] in selected} != reruns:
                result["cost_comparison_unavailable"] = "Different prediction configuration"
            elif direct["reused"] or metrics["reused"] or batch["reused"]:
                result["cost_comparison_unavailable"] = "Reused predictions, use fresh output directories"
            elif not metrics["allocated_gpu_hours"]:
                result["cost_comparison_unavailable"] = "No GPU allocation recorded"
            else:
                result["wall_speedup"] = direct["wall_seconds"] / metrics["wall_seconds"]
                result["gpu_hours_saved"] = direct["allocated_gpu_hours"] - metrics["allocated_gpu_hours"]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="structppi bench screen", description=__doc__)
    parser.add_argument("-i", "--input", type=Path, required=True, help="Completed screen directory")
    parser.add_argument("--labels", type=Path, help="protein1, protein2, label 表格，兼容 pair、label 两列 TSV")
    parser.add_argument("--fasta", type=Path, help="可选，按 FASTA 解析标注表中的 ID")
    parser.add_argument("--baseline", type=Path, help="Direct multi-record run covering all candidates")
    parser.add_argument("--top-k", type=positive_int, help="Re-evaluate at K without running inference")
    parser.add_argument("-o", "--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args(argv)
    if args.fasta and not args.labels:
        parser.error("--fasta requires --labels")
    if not args.labels and not args.baseline:
        parser.error("Specify --labels, --baseline or both")
    try:
        report = evaluate(args.input, labels=args.labels, baseline=args.baseline, k=args.top_k, fasta=args.fasta)
        if args.output:
            write_json(args.output, report)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.exit(1, f"bench screen: {exc}\n")
    return 0
