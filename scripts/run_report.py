"""Report the requested models and seeds for one run, including unsuccessful predictions."""

import csv
import json
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import NamedTuple

if __package__:
    from . import config
else:
    import config


EVENT_PREFIX = "STRUCTPPI_TASK\t"
FIELDS = ("query", "target", "mode", "job", "model", "seed", "stage", "status", "reason",
          "inference", "infer_seconds", "ipsae", "structure", "pae_cutoff", "dist_cutoff")


class Prediction(NamedTuple):
    name: str
    model: str
    seed: int


def predictions(models, seeds):
    selected = config.MODELS if "all" in models else dict.fromkeys(models)
    for model in selected:
        for seed in dict.fromkeys(seeds or [None]):
            if seed is None:
                yield Prediction(model, model, config.MODELS[model].inference_defaults["seed"])
            else:
                yield Prediction(config.SEEDED_PREDICTION_PATTERN.format(model=model, seed=seed), model, seed)


def task_event(enabled, name, status, **details):
    if enabled:
        print(EVENT_PREFIX + json.dumps({"job": name, "status": status, **details}), flush=True)


def write_table(path, fields, rows):
    with TemporaryDirectory(prefix=".report-", dir=path.parent) as temp:
        staged = Path(temp) / path.name
        with staged.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fields, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        staged.replace(path)


class RunReport:
    def __init__(self, root, rows):
        self.root = root
        self.rows = {row["job"]: row for row in rows}

    @classmethod
    def start(cls, root, query, target, trim, jobs):
        rows = []
        for job in jobs:
            row = dict.fromkeys(FIELDS, "")
            row.update(query=query, target=target, mode="trimmed" if trim else "full",
                       job=job.name, model=job.model, seed=str(job.seed), stage="msa", status="pending")
            rows.append(row)
        report = cls(root, rows)
        report.save()
        return report

    @classmethod
    def load(cls, root):
        path = root / config.TASKS_FILENAME
        if not path.is_file():
            return None
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if tuple(reader.fieldnames or ()) != FIELDS:
                raise ValueError(f"Invalid task report: {path}")
            rows = list(reader)
        if not rows:
            raise ValueError(f"Empty task report: {path}")
        return cls(root, rows)

    def begin(self, stage):
        for row in self.rows.values():
            if stage == "score" and row["stage"] != "score" and (row["stage"], row["status"]) != ("infer", "ready"):
                continue
            row.update(stage=stage, status="pending" if stage == "infer" else "running", reason="",
                       ipsae="", structure="", pae_cutoff="", dist_cutoff="")
        self.save()

    def inference_event(self, payload):
        event = json.loads(payload)
        row = self.rows[event.pop("job")]
        row.update(event)
        write_table(self.root / config.TASKS_FILENAME, FIELDS, self.rows.values())
        return row

    def finish(self, stage, code, reason, scores=None):
        for row in self.rows.values():
            if row["stage"] != stage or row["status"] not in {"running", "pending"}:
                continue
            if stage == "score" and scores is not None:
                score = scores.get(row["job"], {})
                value = score.get("ipsae") or ""
                structure = Path(config.RESULT_DIRS["infer"]) / row["job"] / config.STRUCTURE_CIF
                if value and math.isfinite(float(value)) and (self.root / structure).is_file():
                    row.update(status="ok", structure=str(structure), ipsae=value,
                               pae_cutoff=score["pae_cutoff"], dist_cutoff=score["dist_cutoff"])
                    continue
                row["reason"] = score.get("ipsae_error") or "Missing finite ipSAE or structure"
            if code or stage in ("score", "infer"):
                row.update(status="interrupted" if code == 130 else "failed",
                           reason=row["reason"] or reason or f"{stage} produced no result for {row['job']}")
            else:
                row["status"] = "ready"
        self.save()

    def save(self):
        rows = list(self.rows.values())
        write_table(self.root / config.TASKS_FILENAME, FIELDS, rows)
        summary = {key: rows[0][key] for key in ("query", "target", "mode")}
        errors = [row for row in rows if row["status"] in {"failed", "interrupted"}]
        summary.update(planned=len(rows), completed=sum(row["status"] == "ok" for row in rows),
                       failed=len(errors), errors=" | ".join(
                           f"{row['job']} ({row['stage']}): {row['reason']}" for row in errors))
        for model in dict.fromkeys(row["model"] for row in rows):
            good = [row for row in rows if row["model"] == model and row["status"] == "ok"]
            scores = sorted(float(row["ipsae"]) for row in good)
            stats = dict.fromkeys(("ipsae_median", "ipsae_min", "ipsae_max", "seed", "ipsae", "structure"), "")
            if good:
                middle = median(scores)
                low, high = scores[(len(scores) - 1) // 2], scores[len(scores) // 2]
                central = (row for row in good if low <= float(row["ipsae"]) <= high)
                representative = min(central, key=lambda row: int(row["seed"]))
                stats.update(ipsae_median=middle, ipsae_min=min(scores), ipsae_max=max(scores),
                             **{key: representative[key] for key in ("seed", "ipsae", "structure")})
            summary[f"{model}.n"] = len(good)
            summary.update({f"{model}.{key}": value for key, value in stats.items()})
        write_table(self.root / config.SUMMARY_FILENAME, summary.keys(), [summary])

    def announce(self):
        completed = sum(row["status"] == "ok" for row in self.rows.values())
        failed = sum(row["status"] in {"failed", "interrupted"} for row in self.rows.values())
        print(f"Completed {completed}/{len(self.rows)} predictions with scores, {failed} failed or interrupted. "
              f"Summary: {self.root / config.SUMMARY_FILENAME}", flush=True)
