"""Read ordered pairs once for prediction, export and offline evaluation."""

import csv
from collections import defaultdict

if __package__:
    from .utils import protein_records, protein_sequence
else:
    from utils import protein_records, protein_sequence

COLUMNS = ("protein1", "protein2", "label")


def chain_index(records):
    """The first occurrence of each sequence defines its canonical screen ordinal."""
    names, positions = defaultdict(set), {}
    for index, (name, digest) in enumerate(records):
        names[name].add(digest)
        positions.setdefault(digest, index)
    return names, positions


def screen_pair_name(query_index, target_index, target_count):
    return f"pair_{query_index * target_count + target_index + 1:09d}"


def table_rows(path, *, optional_label=False, screen=False):
    """Return line numbers and original values. A file uses a single column layout."""
    records = []
    width = None
    delimiter = None
    legacy = False
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            if delimiter is None:
                delimiter = "\t" if "\t" in line else "," if "," in line else " "
            try:
                fields = next(csv.reader([line.strip(" \r\n")], delimiter=delimiter, skipinitialspace=True, strict=True))
            except csv.Error as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            fields = tuple(value.strip() for value in fields)
            if width is None:
                width = len(fields)
                header = tuple(v.lower() for v in fields)
                legacy = screen and header == ("pair", "label")
                if legacy or header == COLUMNS or (optional_label and header == COLUMNS[:2]):
                    continue
            if len(fields) != width or width not in ((2, 3) if optional_label or legacy else (3,)) or not all(fields[:2]):
                expected = "protein1, protein2 and optional label" if optional_label else "protein1, protein2 and label"
                raise ValueError(f"{path}:{number}: expected {expected}")
            if (width == 3 or legacy) and fields[-1] not in ("0", "1"):
                raise ValueError(f"{path}:{number}: label must be 0 or 1")
            records.append((number, fields))
    if not records:
        raise ValueError(f"No {'input' if optional_label else 'labelled'} pairs in {path}")
    return records


def fasta_lookup(fasta, records):
    fasta = fasta.expanduser()
    files = [fasta] if not fasta.is_dir() else sorted(
        f for f in fasta.iterdir() if f.is_file() and f.suffix.lower() in (".fa", ".faa", ".fasta"))
    wanted = {key for _, fields in records for key in fields[:2]}
    lookup = {}
    for file in files:
        entries = protein_records(file)
        if fasta.is_dir() and len(entries) == 1:
            entries.append((file.stem, entries[0][1]))
        for key, seq in entries:
            if key in wanted and lookup.setdefault(key, seq) != seq:
                raise ValueError(f"Conflicting FASTA sequences for {key!r}")
    return lookup


def sequence_pairs(path, fasta=None, *, optional_label=False):
    records = table_rows(path, optional_label=optional_label)
    lookup = fasta_lookup(fasta, records) if fasta is not None else None
    for number, fields in records:
        if lookup is not None:
            try:
                sequences = tuple(lookup[key] for key in fields[:2])
            except KeyError as exc:
                raise ValueError(f"{path}:{number}: missing FASTA ID {exc}") from exc
        else:
            sequences = tuple(protein_sequence(v, f"{path}:{number}: {column}")
                              for column, v in zip(COLUMNS[:2], fields[:2]))
        yield fields, sequences


def prediction_rows(path):
    """One ordered pair per data row, with the optional label kept out of prediction identity."""
    if path.suffix.lower() in (".fa", ".faa", ".fasta", ".fas"):
        raise ValueError("FASTA is not a pair table. Use -i pairs.tsv (protein1, protein2, optional label)")
    return list(sequence_pairs(path.expanduser(), optional_label=True))


def prediction_columns(rows):
    queries = [(fields[0], seqs[0]) for fields, seqs in rows]
    targets = [(fields[1], seqs[1]) for fields, seqs in rows]
    labels = [fields[2] if len(fields) == 3 else "" for fields, _ in rows]
    return queries, targets, labels


def row_pair_index(plan):
    """Index the first occurrence of each pair in a row-based run or screen."""
    index = {}
    for i, ((_, q), (_, t)) in enumerate(zip(plan["queries"], plan["targets"], strict=True), 1):
        index.setdefault((q, t), f"pair_{i:09d}")
    return index
