"""Validation and offline inspection of interchain contact probability matrices."""

import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import config
    from .run_report import write_table
else:
    import config
    from run_report import write_table


# Embed small results for one-click viewing. Large runs keep a single copy of each matrix.
EMBED_LIMIT = 4 * 1024 * 1024


def validate_contacts(result, sequences):
    """Check the native two-chain block before making it available to readers."""
    path = result / config.CONTACT_FILENAME
    if path.is_symlink() or not path.is_file() or set(result.iterdir()) != {path}:
        raise ValueError(f"Expected only {path.name} from the contact-only backend")
    return max_contact_probability(path, sequences)


def max_contact_probability(path, sequences):
    """Validate the saved query × target block and return its largest residue-pair probability."""
    import numpy as np

    shape = tuple(map(len, sequences))
    try:
        matrix = np.load(path, allow_pickle=False, mmap_mode="r")
    except (EOFError, ValueError) as exc:
        raise ValueError(f"Unreadable contact map: {path}") from exc
    if (not isinstance(matrix, np.memmap) or matrix.dtype != np.dtype("<f4") or matrix.shape != shape
            or not matrix.flags.c_contiguous or matrix.offset + matrix.nbytes != path.stat().st_size):
        raise ValueError(f"Expected a float32 contact map with shape {shape}")
    maximum = float(matrix.max())
    if not (0 <= matrix.min() and maximum <= 1):
        raise ValueError("Contact probabilities must be finite and between 0 and 1")
    return maximum


def contact_rows(pairs, aliases, tasks, jobs):
    """Keep the FASTA product order, with one row per model and no cross-model score."""
    for name in sorted((*pairs, *aliases)):
        canonical, pair = aliases[name] if name in aliases else (name, pairs[name])
        query, target = pair
        for job, task in zip(jobs, tasks[Path(canonical)], strict=True):
            yield dict(pair=name, canonical_pair=canonical, query=query[0], target=target[0],
                       query_length=len(query[1]), target_length=len(target[1]), model=job.model, seed=job.seed,
                       status=task["status"], inference="alias" if name != canonical else task.get("inference", ""),
                       contact_map=task.get("prediction", ""), reason=task.get("reason", ""))


def write_report(report, viewer, pairs, aliases, tasks, jobs):
    """Index each canonical pair once in the viewer. The table includes aliases and failures."""
    def rows():
        return contact_rows(pairs, aliases, tasks, jobs)

    write_table(report, ("pair", "canonical_pair", "query", "target", "query_length", "target_length", "model",
                         "seed", "status", "inference", "contact_map", "reason"), rows())
    index = {}
    size = 0
    for row in rows():
        if row["pair"] != row["canonical_pair"] or not row["contact_map"]:
            continue
        entry = index.setdefault(row["pair"], dict(pair=row["pair"], query=row["query"], target=row["target"],
                                                  height=row["query_length"], width=row["target_length"], maps=[]))
        entry["maps"].append(dict(model=row["model"], seed=row["seed"], path=row["contact_map"]))
        size += 4 * entry["width"] * entry["height"] + 128
    for entry in index.values():
        for item in entry["maps"]:
            path = report.parent / item["path"]
            if size <= EMBED_LIMIT:
                item["data"] = base64.b64encode(path.read_bytes()).decode("ascii")
            else:
                record = json.loads(path.with_name(config.PREDICTION_FILENAME).read_bytes())
                item["sha256"] = record["artifacts"][path.name]
    # FASTA identifiers never become executable markup, including literal closing script tags.
    payload = json.dumps(list(index.values()), separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_name("contacts.html").read_text(encoding="utf-8")
    with TemporaryDirectory(prefix=".report-", dir=viewer.parent) as temp:
        staged = Path(temp) / viewer.name
        staged.write_text(template.replace("__CONTACT_INDEX__", payload), encoding="utf-8")
        staged.replace(viewer)
