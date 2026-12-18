"""Local discovery and isolated, first-use setup for optional terminal cropping."""

import fcntl
import hashlib
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import config
    from .utils import file_sha256
else:
    import config
    from utils import file_sha256


BINARIES = ("chkparse", "disopred2", "diso_neu_net", "diso_neighb", "combine")
DATA_FILES = (
    "Nweights.dat",
    "Mweights.dat",
    "Cweights.dat",
    "2weights.dat",
    "linScale.dat",
    "weights.dat.nmr_nonpdb",
    "weights_comb.dat",
    "dso.lst",
)
REVISION = "d4eb64cd16500d09c3743e16b637feac1be8f8e3"
DISOPRED = (
    f"https://codeload.github.com/psipred/disopred/tar.gz/{REVISION}",
    "6eaf0e75b96bc948781d5f8aa495495213930ff9d10a42c6a4678ff7e0895112",
)
LIBRARY = (
    "https://bioinf.cs.ucl.ac.uk/downloads/DISOPRED/dso_lib.tar.gz",
    "c4e77587e78b85b330d7834fe66786cc3c0e170258336636c71f6cd98a32f345",
)
BLAST_VERSION = "2.17.0"
BLAST = {
    "x86_64": ("x64", "3888112d8207831aa47371d93583c601f058f88b5db22dc782438b039a3a411b"),
    "aarch64": ("aarch64", "cb9ac252a1ac8767d90b0bf0a38486f3cb94f71ef9b6b8d194ded19b30250daf"),
}


def available_cpus() -> int:
    """Respect the process CPU set and any tighter cgroup-v2 quota."""
    count = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    try:
        count = min(count, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    mount = Path("/sys/fs/cgroup")
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if not line.startswith("0::"):
                continue
            group = (mount / line[3:].lstrip("/")).resolve()
            while group.is_relative_to(mount):
                limit = group / "cpu.max"
                if limit.is_file():
                    quota, period = limit.read_text().split()
                    if quota != "max":
                        count = min(count, int(quota) // int(period))
                group = group.parent
    except (OSError, ValueError, ZeroDivisionError):
        pass
    return max(1, count)


def _download(url: str, dest: Path) -> None:
    subprocess.run(
        [
            "curl",
            "-q",
            "--proto",
            "=https",
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--retry",
            "2",
            "--connect-timeout",
            "20",
            "--speed-limit",
            "1",
            "--speed-time",
            "120",
            "--output",
            dest,
            url,
        ],
        check=True,
    )


def _unpack(archive: Path, folder: Path, name: str) -> None:
    # Copy only regular files below the top-level directory. Never follow archive links.
    with tarfile.open(archive, "r|gz") as package:
        for member in package:
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe entry in {name}: {member.name}")
            if not member.isfile() or len(path.parts) < 2:
                continue
            relative = Path(*path.parts[1:])
            if name == "PSI-BLAST" and str(relative) not in ("bin/psiblast", "LICENSE", "BLAST_PRIVACY"):
                continue
            dest = folder / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            with package.extractfile(member) as source, dest.open("xb") as out:
                shutil.copyfileobj(source, out)
            if relative.parts[0] == "bin":
                dest.chmod(0o755)


def _install(folder: Path, name: str, source: tuple[str, str]) -> None:
    """Share downloads between workers. Publish a component only after successful extraction."""
    folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (folder.parent / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if folder.is_dir():
            return
        url, expected = source
        print(f"Preparing {name} for --crop in {folder}", file=sys.stderr, flush=True)
        with TemporaryDirectory(dir=folder.parent) as tmp:
            archive, staged = Path(tmp) / "download.tar.gz", Path(tmp) / "package"
            try:
                _download(url, archive)
                if file_sha256(archive) != expected:
                    raise ValueError(f"SHA-256 mismatch for {name} from {url}")
                _unpack(archive, staged, name)
                if name == "DISOPRED3" and platform.machine() != "x86_64":
                    subprocess.run(["make", "-B", *BINARIES], cwd=staged / "src", check=True)
                    for binary in BINARIES:
                        (staged / "src" / binary).replace(staged / "bin" / binary)
                staged.rename(folder)
            except (OSError, tarfile.TarError, EOFError, subprocess.SubprocessError) as exc:
                raise RuntimeError(f"Could not prepare {name} from {url}: {exc}") from exc


@dataclass(frozen=True)
class CropTools:
    home: Path
    library: Path
    psiblast: Path

    @property
    def programs(self) -> list[Path]:
        return [self.home / "bin" / name for name in BINARIES] + [self.psiblast]

    def validate(self) -> str:
        """Check local inputs and preserve the existing trim cache fingerprint."""
        for program in self.programs:
            if not program.is_file() or not os.access(program, os.X_OK):
                raise FileNotFoundError(f"Cannot execute {program}")
        for name in DATA_FILES:
            path = self.home / "data" / name
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"Missing DISOPRED3 data: {path}")
        digest = hashlib.sha256()
        listing = self.home / "data/dso.lst"
        names = [name for name in listing.read_text().split() if not name.startswith("#")]
        if not names:
            raise ValueError(f"Empty DISOPRED3 library index: {listing}")
        for name in names:
            path = self.library / f"{name}.dso"
            entry = path.stat()
            if not stat.S_ISREG(entry.st_mode) or not entry.st_size:
                raise ValueError(f"Invalid DISOPRED3 reference: {path}")
            digest.update(f"{name} {entry.st_size} {entry.st_mtime_ns}\n".encode())
        return digest.hexdigest()


class NotPrepared(RuntimeError):
    """Optional components absent from the local cache during read-only discovery."""


def resolve(root: Path, *, prepare: bool = False) -> CropTools:
    """Prefer existing installations. Only write under the managed tool directory."""
    base = root / "tools" / "crop"
    arch = platform.machine()
    home_env = os.getenv(config.DISOPRED_HOME_ENV)
    home = Path(home_env).expanduser().resolve() if home_env else base / f"disopred-{REVISION[:12]}-{arch}"
    lib_env = os.getenv("DSO_LIB_PATH")
    library = Path(lib_env).expanduser().resolve() if lib_env else home / "dso_lib"
    blast = shutil.which("psiblast")
    blast_dir = base / f"blast-{BLAST_VERSION}-{arch}"
    psiblast = Path(blast).resolve() if blast else blast_dir / "bin/psiblast"

    missing = {}
    if home_env and not all((home / part).is_dir() for part in ("bin", "data")):
        raise FileNotFoundError(f"Invalid DISOPRED_HOME: {home}")
    if not home.is_dir():
        missing["DISOPRED3"] = (home, DISOPRED)
    if lib_env and not library.is_dir():
        raise FileNotFoundError(f"Invalid DSO_LIB_PATH: {library}")
    if not library.is_dir():
        library = base / f"dso_lib-{LIBRARY[1][:12]}"
        if not library.is_dir():
            missing["dso_lib"] = (library, LIBRARY)
    if not psiblast.is_file():
        if sys.platform != "linux" or arch not in BLAST:
            raise RuntimeError("Install NCBI BLAST+ and put psiblast on PATH for this platform")
        variant, digest = BLAST[arch]
        filename = f"ncbi-blast-{BLAST_VERSION}+-{variant}-linux.tar.gz"
        url = f"https://ftp.ncbi.nlm.nih.gov/blast/executables/blast+/{BLAST_VERSION}/{filename}"
        missing["PSI-BLAST"] = (blast_dir, (url, digest))

    if missing and not prepare:
        raise NotPrepared(", ".join(missing))
    for name, (folder, source) in missing.items():
        _install(folder, name, source)
    return CropTools(home, library, psiblast)
