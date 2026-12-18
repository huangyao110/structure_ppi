"""Export cropped pairs and a reusable, sequence-indexed alignment directory."""

import csv
import sys
from concurrent.futures import as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import config
    from .msa_cache import copy_alignment, find_cached_alignments, update_msa_index
    from .pair_inputs import COLUMNS
    from .trim_disorder import crop_workers, trim_session
    from .utils import build_hash_output_dir, file_sha256, md5_str
else:
    import config
    from msa_cache import copy_alignment, find_cached_alignments, update_msa_index
    from pair_inputs import COLUMNS
    from trim_disorder import crop_workers, trim_session
    from utils import build_hash_output_dir, file_sha256, md5_str


def prepare_chains(session, sequences, alignments):
    pending, crops, errors = {}, {}, {}
    for seq in sequences:
        if seq not in alignments:
            errors[seq] = "missing MSA"
            continue
        try:
            pending[session.prefetch(seq, alignments[seq])] = seq
        except (OSError, ValueError) as exc:
            errors[seq] = str(exc)
    for i, future in enumerate(as_completed(pending), 1):
        seq = pending[future]
        try:
            crops[seq] = future.result()
        except (OSError, ValueError, RuntimeError) as exc:
            errors[seq] = str(exc)
        if i % 25 == 0 or i == len(pending):
            print(f"Trim: {i}/{len(pending)} chains, {session.hits} persistent cache hits", flush=True)
    return crops, errors


def export_rows(root, rows, crops, errors):
    msa = root / "msa_db"
    msa.mkdir()
    published, digests = {}, {}
    written = conflicts = 0
    with (
        (root / "pairs.tsv").open("w", encoding="utf-8", newline="") as pairs,
        (root / "mapping.tsv").open("w", encoding="utf-8", newline="") as mapping,
    ):
        table = csv.writer(pairs, delimiter="\t", lineterminator="\n")
        report = csv.writer(mapping, delimiter="\t", lineterminator="\n")
        table.writerow(COLUMNS[:len(rows[0][0])])
        report.writerow(("input_row", "output_row", *COLUMNS, "start1", "end1", "start2", "end2",
                         "status", "msa_conflict", "reason"))
        for number, (fields, seqs) in enumerate(rows, 1):
            reasons = [f"protein{i}: {errors[s]}" for i, s in enumerate(seqs, 1) if s in errors]
            coords = [(crops[s].start, crops[s].end) if s in crops else ("", "") for s in seqs]
            different = []
            if not reasons:
                trimmed = []
                for i, seq in enumerate(seqs, 1):
                    crop = crops[seq]
                    short = seq[crop.start - 1:crop.end]
                    trimmed.append(short)
                    digest = crop.digests[config.A3M_FILENAME]
                    if short not in published:
                        folder = build_hash_output_dir(msa, md5_str(short), config.MSA_HASH_DEPTH)
                        folder.mkdir(parents=True)
                        dest = folder / config.A3M_FILENAME
                        copy_alignment(crop.directory / config.A3M_FILENAME, dest, short)
                        if file_sha256(dest) != digest:
                            raise ValueError(f"Changed cropped alignment for input row {number}")
                        published[short], digests[short] = dest, digest
                    elif digests[short] != digest:
                        different.append(f"protein{i}")
                table.writerow((*trimmed, *fields[2:]))
                written += 1
                conflicts += bool(different)
            report.writerow((number, written if not reasons else "", *seqs, fields[2] if len(fields) == 3 else "",
                             *coords[0], *coords[1], "failed" if reasons else "ok", ",".join(different),
                             " | ".join(reasons)))
    update_msa_index(msa, published)
    if conflicts:
        print(f"Warning: {conflicts} rows share a cropped sequence with different A3Ms. "
              "Kept the first alignment in input order. See mapping.tsv (msa_conflict).", file=sys.stderr)
    return written


def trim_table(rows, msa_dir, output, workers):
    msa_dir = msa_dir.expanduser().resolve()
    output = output.expanduser().resolve()
    if not msa_dir.is_dir():
        raise ValueError(f"MSA directory does not exist: {msa_dir}")
    if output.is_relative_to(msa_dir) or msa_dir.is_relative_to(output):
        raise ValueError("Use separate input MSA and output directories")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Use a new or empty trim output directory: {output}")
    sequences = list(dict.fromkeys(seq for _, pair in rows for seq in pair))
    alignments = find_cached_alignments(msa_dir, sequences)
    workers = crop_workers(workers, len(alignments))
    print(f"Trim: {len(rows)} rows, {len(sequences)} distinct chains, {len(alignments)} alignments, "
          f"up to {workers} concurrent chains", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "output"
        staged.mkdir()
        with trim_session(Path(tmp), workers) as session:
            crops, errors = prepare_chains(session, sequences, alignments)
            written = export_rows(staged, rows, crops, errors)
        staged.rename(output)
    print(f"Trim: {written}/{len(rows)} rows written, {len(rows) - written} failed. "
          f"Results: {output}/pairs.tsv, msa_db/, mapping.tsv")
    return int(written != len(rows))
