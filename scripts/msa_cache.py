"""Resolve and index validated local A3M files."""

import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable, Iterator

if __package__:
    from . import config
    from .utils import build_hash_output_dir, fasta_entries, md5_str, read_hash_dir_map, write_hash_dir_map
else:
    import config
    from utils import build_hash_output_dir, fasta_entries, md5_str, read_hash_dir_map, write_hash_dir_map


def a3m_query(path: Path) -> str | None:
    try:
        if not path.is_file():
            return None
        with path.open() as handle:
            _, query = next(fasta_entries(handle, a3m=True), ("", ""))
    except (OSError, ValueError):
        return None
    return query if query and query.isascii() else None


def alignment_files(root: Path) -> Iterator[Path]:
    for path in root.rglob(config.A3M_FILENAME):
        parents = path.relative_to(root).parts[:-1]
        if all(not name.startswith(config.MSA_WORK_PREFIX) for name in parents):
            yield path


def copy_alignment(source: Path, destination: Path, sequence: str) -> None:
    """Verify the copied query before publishing from a possibly live cache."""
    shutil.copyfile(source, destination)
    if (a3m_query(destination) or "").upper() != sequence.upper():
        raise ValueError(f"Shared MSA changed during import: {source}")


def merge_msa_directories(sources: Iterable[Path], output: Path, depth: int = config.MSA_HASH_DEPTH, *, emit=print):
    """Publish a standalone cache. Source order breaks ties between alignments for the same query."""
    roots = list(dict.fromkeys(path.expanduser().resolve() for path in sources))
    output = output.expanduser().resolve()
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(f"MSA cache directory does not exist: {root}")
        if output.is_relative_to(root) or root.is_relative_to(output):
            raise ValueError(f"MSA input and output directories must be separate: {root}, {output}")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Use a new or empty MSA output directory: {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=config.MSA_WORK_PREFIX, dir=output.parent) as temporary:
        staged = Path(temporary) / "msa"
        alignments = {}
        duplicates = invalid = 0
        for root in roots:
            before = len(alignments)
            for path in sorted(alignment_files(root)):
                query = a3m_query(path)
                if not query or not query.isalpha():
                    invalid += 1
                    emit(f"Skipping invalid A3M query: {path}")
                    continue
                sequence = query.upper()
                if sequence in alignments:
                    duplicates += 1
                    continue
                folder = build_hash_output_dir(staged, md5_str(sequence), depth)
                folder.mkdir(parents=True)
                dest = folder / config.A3M_FILENAME
                copy_alignment(path, dest, sequence)
                alignments[sequence] = dest
            emit(f"Imported {len(alignments) - before} alignments from {root}")
        if not alignments:
            raise ValueError(f"No valid {config.A3M_FILENAME} files found in the input directories")
        update_msa_index(staged, alignments)
        staged.rename(output)
    emit(f"Merged {len(alignments)} unique alignments into {output} (duplicates={duplicates}, invalid={invalid})")


def find_cached_alignments(root: Path, sequences: Iterable[str], depth: int = config.MSA_HASH_DEPTH) -> dict[str, Path]:
    digests = {sequence: md5_str(sequence) for sequence in dict.fromkeys(sequences)}
    if not digests:
        return {}
    by_hash = read_hash_dir_map(root, set(digests.values()))
    alignments = {}
    missing: dict[str, list[str]] = {}
    for sequence, digest in digests.items():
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
    additions = {md5_str(sequence): path.parent.resolve() for sequence, path in alignments.items()}
    if read_hash_dir_map(root, set(additions)) == additions:
        return
    by_hash = read_hash_dir_map(root)
    by_hash.update(additions)
    rows = [(digest, os.path.relpath(folder, root)) for digest, folder in by_hash.items()]
    with TemporaryDirectory(prefix=".msa-index-", dir=root) as temporary:
        index = Path(temporary) / config.MSA_INDEX_FILENAME
        write_hash_dir_map(index, sorted(rows))
        index.replace(root / index.name)
