"""Private, process-safe storage for completed per-chain crops."""

import fcntl
import json
import logging
import os
import shutil
import zlib
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

if __package__:
    from . import config
    from .utils import file_sha256, sha256_str
else:
    import config
    from utils import file_sha256, sha256_str


FILES = ("disorder.diso", config.A3M_FILENAME)


def cache_root():
    override = os.getenv("STRUCTPPI_CROP_CACHE")
    if override == "off":
        return None
    if override:
        return Path(override).expanduser()
    return Path(os.getenv("XDG_CACHE_HOME") or "~/.cache").expanduser() / "structppi" / "crop"


def cache_key(inputs, settings):
    return sha256_str(json.dumps([1, inputs, settings], sort_keys=True))


@contextmanager
def locked_entry(root, key):
    """Hold one lock through a miss so concurrent jobs only compute the chain once."""
    if root is None:
        yield None
        return
    folder = root / key[:2]
    lock = None
    try:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        folder.mkdir(mode=0o700, exist_ok=True)
        lock = (folder / (key + ".lock")).open("a")
        fcntl.flock(lock, fcntl.LOCK_EX)
    except OSError as exc:
        if lock is not None:
            lock.close()
        logging.warning("Crop cache unavailable, continuing without it: %s", exc)
        yield None
        return
    with lock:
        yield folder / (key + ".zip")


def restore(entry, directory):
    """Unpack only known filenames into scratch space, never into a pair result."""
    if entry is None or not entry.is_file():
        return None
    try:
        with ZipFile(entry) as archive, TemporaryDirectory(dir=directory.parent) as tmp:
            metadata = json.loads(archive.read("chain.json"))
            rows = metadata["rows"]
            if (metadata["key"] != entry.stem or type(rows) is not int
                    or not 2 <= rows <= config.DISOPRED_PROFILE_ROWS):
                raise ValueError("invalid crop metadata")
            staged = Path(tmp) / "chain"
            staged.mkdir()
            digests = {}
            for name in FILES:
                with archive.open(name) as source, (staged / name).open("wb") as dest:
                    shutil.copyfileobj(source, dest)
                digests[name] = file_sha256(staged / name)
            if digests != metadata["files"]:
                raise ValueError("crop checksum mismatch")
            staged.rename(directory)
            return rows, digests
    except (OSError, ValueError, TypeError, KeyError, BadZipFile, EOFError, RuntimeError, zlib.error) as exc:
        logging.warning("Ignoring damaged crop cache entry %s: %s", entry, exc)
        return None


def store(entry, result):
    """Publish the entire crop atomically. Cache I/O must not invalidate a good result."""
    if entry is None:
        return
    try:
        with TemporaryDirectory(dir=entry.parent) as tmp:
            staged = Path(tmp) / entry.name
            with ZipFile(staged, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
                for name in FILES:
                    archive.write(result.directory / name, name)
                archive.writestr("chain.json", json.dumps({
                    "key": entry.stem, "rows": result.rows,
                    "files": {name: result.digests[name] for name in FILES},
                }))
            staged.replace(entry)
    except OSError as exc:
        logging.warning("Could not save crop cache entry %s: %s", entry, exc)
