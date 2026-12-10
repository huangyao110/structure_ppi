"""Resolve and index validated local A3M files."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable, Iterator

from Bio import SeqIO

if __package__:
    from . import config
    from .utils import build_hash_output_dir, md5_str, read_hash_dir_map, write_hash_dir_map
else:
    import config
    from utils import build_hash_output_dir, md5_str, read_hash_dir_map, write_hash_dir_map


def a3m_query(path: Path) -> str | None:
    try:
        if not path.is_file():
            return None
        with path.open() as handle:
            while True:
                start = handle.tell()
                line = handle.readline()
                if line.startswith(">"):
                    handle.seek(start)
                    break
                if not line or (line.strip() and not line.startswith("#")):
                    return None
            record = next(SeqIO.parse(handle, "fasta"), None)
    except (OSError, ValueError):
        return None
    return str(record.seq) if record is not None and record.seq else None


def alignment_files(root: Path) -> Iterator[Path]:
    for path in root.rglob(config.A3M_FILENAME):
        parents = path.relative_to(root).parts[:-1]
        if all(not name.startswith(config.MSA_WORK_PREFIX) for name in parents):
            yield path


def find_cached_alignments(root: Path, sequences: Iterable[str], depth: int = config.MSA_HASH_DEPTH) -> dict[str, Path]:
    by_hash = read_hash_dir_map(root)
    alignments = {}
    missing: dict[str, list[str]] = {}
    for sequence in dict.fromkeys(sequences):
        digest = md5_str(sequence)
        canonical = build_hash_output_dir(root, digest, depth)
        for folder in dict.fromkeys((by_hash.get(digest, canonical), canonical)):
            path = folder / config.A3M_FILENAME
            query = a3m_query(path)
            if query is not None and query.upper() == sequence.upper():
                alignments[sequence] = path
                break
        else:
            missing.setdefault(sequence.upper(), []).append(sequence)

    if missing and root.is_dir():
        for path in alignment_files(root):
            query = a3m_query(path)
            if query is not None:
                for sequence in missing.pop(query.upper(), ()):
                    alignments[sequence] = path
                if not missing:
                    break
    return alignments


def update_msa_index(root: Path, alignments: dict[str, Path]) -> None:
    root = root.resolve()
    by_hash = read_hash_dir_map(root)
    by_hash.update((md5_str(sequence), path.parent.resolve()) for sequence, path in alignments.items())
    rows = [(digest, os.path.relpath(folder, root)) for digest, folder in by_hash.items()]
    with TemporaryDirectory(prefix=".msa-index-", dir=root) as temporary:
        index = Path(temporary) / config.MSA_INDEX_FILENAME
        write_hash_dir_map(index, sorted(rows))
        index.replace(root / index.name)
