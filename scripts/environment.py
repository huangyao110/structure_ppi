"""Install or diagnose the local structure_ppi runtime."""

import argparse
import csv
import ctypes
import ctypes.util
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections import deque
from importlib import metadata
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory, mkdtemp


if __package__:
    from . import cli_options as cli, config, crop_tools, managed_tools
    from .msa_client import server_urls
else:
    import cli_options as cli
    import config
    import crop_tools
    import managed_tools
    from msa_client import server_urls


PROJECT_DIR = Path(__file__).resolve().parents[1]
CUDA_BINARIES = tuple(sorted({model.binary for model in config.MODELS.values() if model.binary}))
ESMFOLD2_PYTHON = ".".join(map(str, config.ESMFOLD2_PYTHON_VERSION))
CORE_PROBE = "import Bio, numpy, pandas, tqdm, matplotlib, seaborn, msgspec"
SIMPLEFOLD2_PROBE = (
    "import torch; from simplefold2 import cli; from simplefold2.confidence import scorer; "
    "from simplefold2.model import sampler, sf2; assert torch.cuda.is_available(), 'PyTorch CUDA unavailable'"
)
ESM_PROBE = (
    f"import sys; assert sys.version_info[:2] == {config.ESMFOLD2_PYTHON_VERSION}, 'Python {ESMFOLD2_PYTHON} required'; "
    "from scripts.esmfold2_common import import_esm; a = import_esm(); "
    "required = ('from_pretrained', 'load_esmc', '_compute_lm_hidden_states', 'set_chunk_size'); "
    "assert all(hasattr(a['ESMFold2Model'], name) for name in required), 'ESMFold2 model API unavailable'"
)


def environment_dir() -> Path:
    return config.environment_dir()


def read_runtime(root: Path) -> dict:
    try:
        settings = json.loads((root / config.RUNTIME_FILENAME).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    python_models = {config.SIMPLEFOLD2}
    if isinstance(settings, dict) and settings.get("esm_backend") == "python":
        python_models.update(config.ESMFOLD2_MODELS)
    models = settings.get("models") if isinstance(settings, dict) else None
    python_only = isinstance(models, list) and all(isinstance(m, str) and m in python_models for m in models)
    keys = ("python",) if python_only and "cuda_dir" not in settings else ("python", "cuda_dir")
    if not isinstance(settings, dict) or any(
        not isinstance(settings.get(key), str) or not Path(settings[key]).is_absolute() for key in keys
    ):
        raise ValueError(f"Invalid environment configuration: {root / config.RUNTIME_FILENAME}")
    if "esm_python" in settings and (not isinstance(settings["esm_python"], str) or not Path(settings["esm_python"]).is_absolute()):
        raise ValueError(f"Invalid ESMFold2 interpreter: {root / config.RUNTIME_FILENAME}")
    if "simplefold2_python" in settings and (not isinstance(settings["simplefold2_python"], str)
                                          or not Path(settings["simplefold2_python"]).is_absolute()):
        raise ValueError(f"Invalid SimpleFold2 interpreter: {root / config.RUNTIME_FILENAME}")
    if "models" in settings:
        models = settings["models"]
        if not isinstance(models, list) or not models or any(not isinstance(model, str) or model not in config.MODELS for model in models):
            raise ValueError(f"Invalid models: {root / config.RUNTIME_FILENAME}")
    return settings


def pip_backend() -> Path | None:
    try:
        from localfold import BIN
    except ModuleNotFoundError as exc:
        if exc.name != "localfold":
            raise
        return None
    return Path(BIN)


def active_runtime(root: Path | None = None) -> dict:
    explicit = root is not None or bool(os.environ.get("STRUCTPPI_ENV_DIR"))
    root = root or environment_dir()
    binary_dir = pip_backend()
    if explicit or binary_dir is None:
        settings = read_runtime(root)
        if settings or binary_dir is None:
            return settings
    return {"python": sys.executable, "cuda_dir": str(binary_dir)}


def apply_runtime(command: str) -> None:
    settings = active_runtime()
    if config.CUDA_DIR_ENV not in os.environ and command in ("infer", "run", "bench", "screen"):
        if native := installed_protenix(environment_dir()):
            os.environ.setdefault(config.PROTENIX_DIR_ENV, str(native))
    if not settings:
        return
    interpreter = settings.get("esm_python") if command.startswith("esmfold2-") else settings["python"]
    if "cuda_dir" in settings:
        os.environ.setdefault(config.CUDA_DIR_ENV, settings["cuda_dir"])
    if command in ("infer", "run", "bench", "screen"):
        if "esm_backend" in settings:
            os.environ.setdefault("STRUCTPPI_ESM_BACKEND", settings["esm_backend"])
        os.environ.setdefault("ESMFOLD2_PYTHON", settings.get("esm_python", sys.executable))
        if "simplefold2_python" in settings:
            os.environ.setdefault("SIMPLEFOLD2_PYTHON", settings["simplefold2_python"])
    if interpreter and Path(sys.executable).absolute() != Path(interpreter):
        flags = ["-B"] if sys.dont_write_bytecode else []
        os.execv(interpreter, [interpreter, *flags, str(PROJECT_DIR / "main.py"), *sys.argv[1:]])


def configured_path(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    return Path(value).expanduser().absolute()


def executable(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    found = shutil.which(os.path.expanduser(str(value)))
    return Path(found).absolute() if found else None


def conda_bases() -> list[Path]:
    candidates = [Path(sys.base_prefix), Path.home() / "miniconda3", Path.home() / "miniforge3"]
    if os.environ.get("CONDA_PREFIX"):
        prefix = Path(os.environ["CONDA_PREFIX"])
        candidates.insert(0, prefix.parent.parent if prefix.parent.name == "envs" else prefix)
    return list(dict.fromkeys(candidates))


def conda_executable(env_name: str, program: str) -> Path | None:
    for base in conda_bases():
        path = executable(base / "envs" / env_name / "bin" / program)
        if path is not None:
            return path
    return None


def probe(command: list[str | Path], timeout: int = 30) -> tuple[bool, str]:
    try:
        completed = subprocess.run(
            command, cwd=PROJECT_DIR, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            errors="replace", timeout=timeout, check=False,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    return completed.returncode == 0, completed.stdout.strip()


def command_error(output: str) -> str:
    return output.splitlines()[-1] if output else "command returned a nonzero exit status"


def install_command(command: list[str | Path], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"+ {shlex.join(map(str, command))}", flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def installed_commit() -> str | None:
    try:
        record = metadata.distribution("structppi").read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    return json.loads(record or "{}").get("vcs_info", {}).get("commit_id")


def update_package(with_esm_python: bool, with_bench: bool = False) -> None:
    repo = f"{config.PROJECT_URL}.git"
    ref = f"refs/heads/{config.UPDATE_BRANCH}"
    result = subprocess.check_output(["git", "ls-remote", "--exit-code", repo, ref], text=True, timeout=60)
    commit, branch = result.split()
    if branch != ref or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"Unexpected Git revision for {ref}")
    extras = []
    if with_bench:
        extras.append("bench")
    if with_esm_python:
        extras.append("esm-python")
    if installed_commit() == commit and not extras:
        print(f"structppi is up to date ({commit[:12]})")
        return

    package = f"structppi[{','.join(extras)}]" if extras else "structppi"
    source = f"{package} @ git+{repo}@{commit}"
    if importlib.util.find_spec("pip") is None:
        # uv-created virtual environments do not necessarily include pip.
        pip = [managed_tools.uv_binary(), "pip", "install", "--python", sys.executable]
        reinstall = "--reinstall"
    else:
        pip = [sys.executable, "-m", "pip", "install"]
        reinstall = "--force-reinstall"
    install_command([*pip, "--upgrade", source])
    # pip can skip replacing a same-version package even when its Git revision changed.
    if installed_commit() != commit:
        install_command([*pip, reinstall, "--no-deps", source])
    if installed_commit() != commit:
        raise RuntimeError(f"Could not verify the installed commit. Expected {commit}")
    print(f"Updated structppi to {metadata.version('structppi')} ({commit[:12]})")


def locate_conda() -> Path:
    for candidate in (os.environ.get("CONDA_EXE"), "conda", *(base / "bin" / "conda" for base in conda_bases())):
        conda = executable(candidate)
        if conda is not None:
            return conda
    raise RuntimeError("Conda is needed to create this dependency in user space. Install Miniconda or load Conda and rerun create.")


def run_conda_install(command: list[str | Path]) -> None:
    print(f"+ {shlex.join(map(str, command))}", flush=True)
    output = deque(maxlen=80)
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace") as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            output.append(line)
        code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, command, output="".join(output))


def install_conda_prefix(prefix: Path, channels: tuple[str, ...], package: str) -> None:
    conda = locate_conda()
    action = "install" if (prefix / "conda-meta" / "history").is_file() else "create"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    channel_args = [arg for channel in channels for arg in ("-c", channel)]
    print(f"[INFO] Preparing {package} in {prefix}", flush=True)
    run_conda_install([conda, action, "--yes", "--prefix", prefix, "--override-channels", *channel_args, package])


def install_venv(root: Path, interpreter: Path, packages: tuple[str, ...], import_code: str) -> Path:
    python = root / "bin/python"
    if not (root / "pyvenv.cfg").is_file():
        install_command([interpreter, "-m", "venv", root])
    elif not python.is_file():
        raise RuntimeError(f"The environment interpreter is unavailable: {python}")
    ok, _ = probe([python, "-B", "-c", import_code])
    if not ok:
        install_command([python, "-m", "pip", "--disable-pip-version-check", "install", "--no-cache-dir", *packages])
    ok, detail = probe([python, "-B", "-c", import_code])
    if not ok:
        raise RuntimeError(f"Imports in {python} failed: {command_error(detail)}")
    print(f"[OK] {python}")
    return python


def choose_esm(explicit: str | None, settings: dict[str, str], root: Path) -> Path:
    candidates = [explicit] if explicit else [
        settings.get("esm_python"), root / "esmfold2/bin/python", conda_executable("esmfold2", "python"), sys.executable,
    ]
    for candidate in candidates:
        python = executable(candidate)
        if python and probe([python, "-B", "-c", ESM_PROBE])[0]:
            print(f"[OK] ESMFold2 Python: {python}")
            return python
    if explicit:
        raise RuntimeError(f"The ESMFold2 API is unavailable in {explicit}")
    python = executable(f"python{ESMFOLD2_PYTHON}")
    if python is None:
        prefix = root / "esmfold2-python"
        python = executable(prefix / "bin/python")
        if python is None:
            install_conda_prefix(prefix, (config.CONDA_FORGE_CHANNEL,), f"python={ESMFOLD2_PYTHON}")
            python = prefix / "bin/python"
    return install_venv(root / "esmfold2", python, (*config.CORE_PACKAGES, config.ESMFOLD2_REQUIREMENT), ESM_PROBE)


def gpu_information() -> tuple[bool, str, list[tuple[str, str, str, str, str]]]:
    ok, output = probe([
        "nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.free,memory.total", "--format=csv,noheader,nounits",
    ], timeout=10)
    if not ok:
        return False, command_error(output), []
    gpus = []
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(row) == 5 and re.fullmatch(r"\d+\.\d+", row[2]) and row[3].isdigit() and row[4].isdigit():
            gpus.append(tuple(row))
    supported = [gpu for gpu in gpus if tuple(map(int, gpu[2].split("."))) >= (7, 5)]
    return bool(supported), "compute capability 7.5 or newer is required", gpus


def cuda_toolkit_candidates() -> list[Path]:
    candidates = []
    for name in ("CUDA_HOME", "CUDA_PATH"):
        configured = os.environ.get(name)
        if configured:
            candidates.append(Path(configured).expanduser().absolute() / "bin" / "nvcc")
    nvcc = executable("nvcc")
    if nvcc is not None:
        candidates.append(nvcc)
    conda = os.environ.get("CONDA_PREFIX")
    if conda:
        candidates.append(Path(conda).expanduser().absolute() / "bin" / "nvcc")
    roots = [Path("/usr/local/cuda"), Path("/opt/cuda"), Path("/usr/lib/cuda")]
    roots.extend(sorted(Path("/usr/local").glob("cuda-*"), reverse=True))
    return [*candidates, *(root / "bin" / "nvcc" for root in roots)]


class NvccUnavailable(RuntimeError):
    """No suitable compiler was found in the selected locations."""


def find_nvcc(minimum: tuple[int, int], candidates: list[Path] | None = None) -> Path:
    checked = set()
    problems = []
    if candidates is None:
        candidates = cuda_toolkit_candidates()
    for candidate in candidates:
        nvcc = executable(candidate)
        if nvcc is None:
            continue
        real_path = nvcc.resolve()
        if real_path in checked:
            continue
        checked.add(real_path)
        ok, output = probe([nvcc, "--version"], timeout=10)
        match = re.search(r"release (\d+)\.(\d+)", output) if ok else None
        if match is None:
            problems.append(f"{nvcc}: {command_error(output)}")
            continue
        version = tuple(map(int, match.groups()))
        if version >= minimum:
            print(f"[OK] CUDA Toolkit {match[1]}.{match[2]}: {nvcc}", flush=True)
            return nvcc
        problems.append(f"{nvcc} reports CUDA {match[1]}.{match[2]}")

    major, minor = minimum
    problem = "No executable nvcc was found" if not checked else "No compatible CUDA Toolkit was found"
    locations = "\n".join(f"  {item}" for item in (problems or candidates))
    raise NvccUnavailable(
        f"{problem}. Building colabfold-cuda requires CUDA Toolkit {major}.{minor} or newer.\n"
        f"Compiler locations checked:\n{locations}\n"
        "If the Toolkit is installed elsewhere, set CUDA_HOME to its installation directory and rerun create.\n"
        "To reuse compiled CUDA binaries, pass --cuda-dir with the directory containing them.\n"
        f"CUDA Toolkit installation guide: {config.CUDA_TOOLKIT_INSTALL_GUIDE}"
    )


def driver_cuda_version() -> tuple[int, int]:
    try:
        driver = ctypes.CDLL("libcuda.so.1")
        version = ctypes.c_int()
        status = driver.cuDriverGetVersion(ctypes.byref(version))
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f"Cannot query the NVIDIA driver's supported CUDA version: {exc}") from exc
    if status or version.value <= 0:
        raise RuntimeError(f"Cannot determine the NVIDIA driver's supported CUDA version (code {status})")
    return version.value // 1000, version.value % 1000 // 10


def install_cuda_release(prefix: Path, release: str) -> None:
    label = f"nvidia/label/cuda-{release}"
    package = f"cuda-toolkit=={release}"
    temporary_http_failure = r"\bHTTP\s+(500|502|503|504)\b"
    try:
        install_conda_prefix(prefix, (label, config.CONDA_FORGE_CHANNEL), f"{label}::{package}")
    except subprocess.CalledProcessError as exc:
        status = re.search(temporary_http_failure, exc.output or "")
        if status is None:
            raise
        print(f"[WARN] Conda returned HTTP {status[1]}; trying Toolkit {release} from NVIDIA's main channel", flush=True)
        try:
            install_conda_prefix(prefix, ("nvidia", config.CONDA_FORGE_CHANNEL), f"nvidia::{package}")
        except subprocess.CalledProcessError as retry_error:
            retry_status = re.search(temporary_http_failure, retry_error.output or "")
            if retry_status is None:
                raise
            raise RuntimeError(
                f"Conda downloads failed with HTTP {status[1]} and HTTP {retry_status[1]} while preparing CUDA Toolkit {release}. "
                "Rerun create when the channels are reachable, or point CUDA_HOME to an existing Toolkit."
            ) from retry_error


def provision_cuda_toolkit(root: Path, minimum: tuple[int, int]) -> Path:
    supported = driver_cuda_version()
    for release in config.CUDA_TOOLKIT_CONDA_RELEASES:
        major, minor, _ = map(int, release.split("."))
        if minimum <= (major, minor) <= supported:
            prefix = root / config.MANAGED_CUDA_TOOLKITS_DIR / release
            print(f"[INFO] NVIDIA driver supports CUDA {supported[0]}.{supported[1]}; selecting Toolkit {release}", flush=True)
            install_cuda_release(prefix, release)
            return find_nvcc(minimum, [prefix / "bin/nvcc"])
    raise RuntimeError(
        f"The driver advertises CUDA {supported[0]}.{supported[1]}. Automatic setup requires a compatible Toolkit "
        f"of at least {minimum[0]}.{minimum[1]}. Ask the system administrator about upgrading the NVIDIA driver."
    )


def cuda_build_compiler(root: Path) -> Path:
    gpus_ok, message, gpus = gpu_information()
    if not gpus_ok:
        raise RuntimeError(f"Cannot build colabfold-cuda: {message}. Verify that nvidia-smi lists the NVIDIA GPU.")
    missing = [name for name in ("git", "bash", "g++") if executable(name) is None]
    if missing:
        raise RuntimeError(f"CUDA build tools missing: {', '.join(missing)}. Install these tools or reuse a compiled backend with --cuda-dir.")
    blackwell_or_newer = any(int(gpu[2].split(".")[0]) >= 10 for gpu in gpus)
    minimum = config.CUDA_TOOLKIT_BLACKWELL_MIN_VERSION if blackwell_or_newer else config.CUDA_TOOLKIT_MIN_VERSION
    managed = sorted((root / config.MANAGED_CUDA_TOOLKITS_DIR).glob("*/bin/nvcc"), reverse=True)
    try:
        return find_nvcc(minimum, [*cuda_toolkit_candidates(), *managed])
    except NvccUnavailable as missing:
        try:
            return provision_cuda_toolkit(root, minimum)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(f"{missing}\nAutomatic Toolkit setup failed: {exc}") from exc


MINI_PATCH = Path(__file__).with_name("native") / "protenix_mini.patch"
CONTACT_PATCH = MINI_PATCH.with_name("contacts.patch")


def contacts_dir(root: Path) -> Path:
    key = hashlib.sha256(config.CUDA_REVISION.encode() + MINI_PATCH.read_bytes() + CONTACT_PATCH.read_bytes())
    return root / "native" / f"contacts-{key.hexdigest()[:16]}"


def protenix_dir(root: Path) -> Path:
    """Keep the Mini-enabled build separate from upstream checkouts and pip wheels."""
    key = hashlib.sha256(config.CUDA_REVISION.encode() + MINI_PATCH.read_bytes()).hexdigest()[:16]
    return root / "native" / f"protenix-{key}"


def installed_protenix(root: Path) -> Path | None:
    # An incomplete source checkout can still run other models or an explicit
    # CUDA backend. Only the managed Mini build needs the bundled patch.
    if not MINI_PATCH.is_file():
        return None
    directory = protenix_dir(root)
    tools = directory / "cpp" / "featurise"
    files = (directory / "cf-af3", tools / "fetch-weights", tools / "af3-featurise")
    return directory if all(os.access(path, os.X_OK) for path in files) else None


def supports_mini(directory: Path) -> bool:
    if not (directory / "cf-af3").is_file():
        return False
    ok, help_text = probe([directory / "cf-af3", "--help"])
    return ok and "protenix_mini" in help_text


def prepare_cuda_source(root: Path) -> None:
    if not (root / ".git").is_dir():
        install_command(["git", "init", "--quiet", root])
        install_command(["git", "remote", "add", "origin", config.CUDA_REPOSITORY], cwd=root)
    ok, origin = probe(["git", "-C", root, "remote", "get-url", "origin"])
    if not ok or origin != config.CUDA_REPOSITORY:
        raise RuntimeError(f"Unexpected Git remote in {root}; use --cuda-dir for your own checkout")
    _, revision = probe(["git", "-C", root, "rev-parse", "HEAD"])
    if revision != config.CUDA_REVISION:
        install_command(["git", "fetch", "--depth", "1", "origin", config.CUDA_REVISION], cwd=root)
        install_command(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=root)
    install_command(["git", "submodule", "update", "--init", "--recursive", "--depth", "1"], cwd=root)


def build_cuda(root: Path, nvcc: Path, binaries: tuple[str, ...]) -> Path:
    prepare_cuda_source(root)
    compile_cuda(root, nvcc, binaries)
    return root


def compile_cuda(root: Path, nvcc: Path, binaries: tuple[str, ...]) -> None:
    real_nvcc = nvcc.resolve()
    roots = (nvcc.parent.parent, real_nvcc.parent.parent)
    conda_prefix = next((path for path in roots if (path / "conda-meta" / "history").is_file()), None)
    cuda_toolkit = conda_prefix or real_nvcc.parent.parent
    compiler_bin = (real_nvcc if conda_prefix is not None else nvcc).parent
    command = ["bash", "build.sh", *(name.removeprefix("cf-") for name in binaries), f"--cuda-home={cuda_toolkit}"]
    build_env = {**os.environ, "CUDA_HOME": str(cuda_toolkit),
                 "PATH": os.pathsep.join((str(compiler_bin), os.environ.get("PATH", os.defpath)))}
    if conda_prefix is not None:
        toolkit_roots = [conda_prefix, *sorted((conda_prefix / "targets").glob("*"))]
        libdirs = os.pathsep.join(str(path / "lib") for path in toolkit_roots if (path / "lib").is_dir())
        includes = os.pathsep.join(str(path / "include") for path in toolkit_roots if (path / "include").is_dir())
        if libdirs:
            command.append(f"--rpath={libdirs}")
            build_env["LIBRARY_PATH"] = os.pathsep.join(filter(None, (libdirs, build_env.get("LIBRARY_PATH"))))
        if includes:
            build_env["CPATH"] = os.pathsep.join(filter(None, (includes, build_env.get("CPATH"))))
    install_command(command, cwd=root, env=build_env)


def archive_cuda_source(source: Path, stage: Path) -> None:
    """Export immutable revisions, including cpp, without copying local builds or edits."""
    revision = config.CUDA_REVISION
    ok, cpp = probe(["git", "-C", source, "rev-parse", "--verify", f"{revision}:cpp"])
    if not ok or not probe(["git", "-C", source / "cpp", "cat-file", "-e", cpp])[0]:
        # Leave an existing checkout (including an unrelated revision) untouched.
        if source.exists():
            source = stage / "checkout"
        prepare_cuda_source(source)
        cpp = subprocess.check_output(["git", "rev-parse", f"{revision}:cpp"], cwd=source, text=True).strip()
    for repo, ref, target in ((source, revision, stage), (source / "cpp", cpp, stage / "cpp")):
        archive = stage / "source.tar"
        install_command(["git", "archive", "--output", archive, ref], cwd=repo)
        shutil.unpack_archive(archive, target)
        archive.unlink()
    # A custom --env-dir may itself live inside another Git repository.
    install_command(["git", "init", "--quiet"], cwd=stage)


def publish_cuda_build(stage, destination, binaries):
    output = stage / "bin"
    tools = output / "cpp" / "featurise"
    tools.mkdir(parents=True)
    (stage / "cpp" / "featurise" / "featurise").rename(tools / "featurise")
    (tools / "fetch-weights").symlink_to("featurise")
    for binary in binaries:
        (stage / binary).rename(output / binary)
        (tools / f"{binary.removeprefix('cf-')}-featurise").symlink_to("featurise")
    if destination.exists():
        destination.rename(stage / "incomplete")
    output.rename(destination)


def build_patched_cuda(root, nvcc, destination, binaries, patches, validate):
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)
        archive_cuda_source(root / "colabfold-cuda", stage)
        for patch in patches:
            install_command(["git", "apply", patch], cwd=stage)
        compile_cuda(stage, nvcc, binaries)
        if not validate(stage):
            raise RuntimeError(f"Built CUDA backend failed its capability check for {destination.name}")
        publish_cuda_build(stage, destination, binaries)
    return destination


def build_protenix(root: Path, nvcc: Path) -> Path:
    """Patch a disposable copy of the pinned CUDA and C++ sources, then publish both tools together."""
    destination = protenix_dir(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if installed_protenix(root) and supports_mini(destination):
        return destination
    return build_patched_cuda(root, nvcc, destination, ("cf-af3",), (MINI_PATCH,), supports_mini)


def supports_contacts(directory, binaries):
    # An unpatched binary must never fall back to normal structure prediction.
    tools = directory / "cpp" / "featurise"
    for binary in binaries:
        feature = tools / f"{binary.removeprefix('cf-')}-featurise"
        if not ((os.access(tools / "fetch-weights", os.X_OK) and os.access(feature, os.X_OK))
                or os.access(directory / "cf-fetch", os.X_OK)):
            return False
        if probe([directory / binary, "--structppi-contact-version"]) != (True, "structppi-contacts-v1"):
            return False
    return True


def contact_backend(explicit, models):
    binaries = selected_binaries(models)
    candidate = configured_path(explicit or os.environ.get(config.CUDA_DIR_ENV))
    if candidate and supports_contacts(candidate, binaries):
        return candidate
    if explicit:
        raise ValueError(f"{candidate} lacks contact-only CUDA support. Remove --cuda-dir to build it automatically.")
    root = environment_dir()
    destination = contacts_dir(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (root / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if supports_contacts(destination, binaries):
            return destination
        both = selected_binaries(config.CONTACT_MODELS)
        print("Preparing the contact-only CUDA backend (first use)", flush=True)
        try:
            return build_patched_cuda(root, cuda_build_compiler(root), destination, both,
                                      (MINI_PATCH, CONTACT_PATCH), lambda stage: supports_contacts(stage, both))
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Failed to build the contact-only CUDA backend: {exc}") from exc


def find_cuda_backend(explicit: str | None, settings: dict, root: Path, binaries: tuple[str, ...]) -> Path | None:
    requested = configured_path(explicit or os.environ.get(config.CUDA_DIR_ENV))
    directories = [requested] if requested else [configured_path(settings.get("cuda_dir")), root / "colabfold-cuda"]
    if not requested:
        path_binary = executable(binaries[0])
        if path_binary:
            directories.append(path_binary.parent)
    for directory in directories:
        if directory and all(executable(directory / name) and probe([directory / name, "--help"])[0] for name in binaries):
            print(f"[OK] colabfold-cuda: {directory}")
            return directory
    if requested:
        raise RuntimeError(f"Expected working {', '.join(binaries)} in {requested}")
    return None


def selected_models(requested: list[str] | None) -> tuple[str, ...]:
    if not requested:
        return tuple(name for name, spec in config.MODELS.items() if spec.binary)
    return config.selected_models(requested)


def selected_binaries(models: tuple[str, ...], backend="cuda") -> tuple[str, ...]:
    needed = {config.MODELS[model].binary for model in models
              if model not in config.ESMFOLD2_MODELS or backend != "python"}
    return tuple(binary for binary in CUDA_BINARIES if binary in needed)


def write_runtime(root: Path, settings: dict) -> None:
    with NamedTemporaryFile(dir=root, delete=False, mode="w", encoding="utf-8") as handle:
        temporary = Path(handle.name)
        try:
            json.dump(settings, handle, indent=2)
            handle.write("\n")
            handle.flush()
            temporary.replace(root / config.RUNTIME_FILENAME)
        finally:
            temporary.unlink(missing_ok=True)


def create(args: argparse.Namespace) -> int:
    root = args.env_dir
    root.mkdir(parents=True, exist_ok=True)
    print(f"Environment directory: {root}", flush=True)
    with (root / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = read_runtime(root)
        models = selected_models(args.model)
        binaries = selected_binaries(models, args.backend)
        cuda_dir = find_cuda_backend(args.cuda_dir, previous, root, binaries) if binaries else None
        need_mini = "protenix-mini" in models and not (cuda_dir and supports_mini(cuda_dir))
        if need_mini and (args.cuda_dir or os.environ.get(config.CUDA_DIR_ENV)):
            raise RuntimeError("Explicit cf-af3 lacks protenix_mini. Remove the CUDA directory override to build it.")
        if need_mini and cuda_dir is None and set(models) <= config.PROTENIX_MODELS:
            cuda_dir = protenix_dir(root)
        build_mini = need_mini and not (installed_protenix(root) and supports_mini(protenix_dir(root)))
        nvcc = cuda_build_compiler(root) if build_mini or (binaries and cuda_dir is None) else None
        python = install_venv(root / "venv", Path(sys.executable), config.CORE_PACKAGES, CORE_PROBE)
        if build_mini:
            build_protenix(root, nvcc)
        if binaries and cuda_dir is None:
            cuda_dir = build_cuda(root / "colabfold-cuda", nvcc, binaries)
        settings = dict(python=str(python), models=list(models))
        if cuda_dir is not None:
            settings["cuda_dir"] = str(cuda_dir)
        if config.SIMPLEFOLD2 in models:
            interpreter = simplefold2_python(args, previous, prepare=True)
            if not interpreter:
                raise RuntimeError("Cannot execute SimpleFold2 Python. Provide --simplefold2-python.")
            if interpreter != managed_tools.installed(root, "simplefold2"):
                settings["simplefold2_python"] = str(interpreter)
        elif "simplefold2_python" in previous:
            settings["simplefold2_python"] = previous["simplefold2_python"]
        if args.backend == "python":
            settings["esm_backend"] = "python"
        if args.with_esm_python or args.esm_python or args.backend == "python":
            settings["esm_python"] = str(choose_esm(args.esm_python, previous, root))
        elif "esm_python" in previous:
            settings["esm_python"] = previous["esm_python"]
        status = doctor(args, settings)
        if status:
            return status
        if __package__:
            from . import weights
        else:
            import weights
        if not args.skip_weights:
            weights.install(args, settings, models)
        elif args.weights_dir:
            weights.remember(config.weights_dir(args.weights_dir), root)
        write_runtime(root, settings)
    print(f"Saved environment settings to {root / config.RUNTIME_FILENAME}")
    return 0


def cuda_driver() -> tuple[bool, str]:
    try:
        driver = ctypes.CDLL("libcuda.so.1")
        code = driver.cuInit(0)
        if code != 0:
            return False, f"cuInit returned CUDA error {code}"
        count = ctypes.c_int()
        code = driver.cuDeviceGetCount(ctypes.byref(count))
        if code != 0 or not count.value:
            return False, f"No visible CUDA device (CUDA error {code})"
        return True, f"{count.value} visible CUDA device(s)"
    except OSError as exc:
        return False, str(exc)


def simplefold2_python(args, settings, *, prepare=False):
    requested = (getattr(args, "simplefold2_python", None) or os.getenv("SIMPLEFOLD2_PYTHON")
                 or settings.get("simplefold2_python"))
    if requested:
        return executable(requested)
    root = getattr(args, "env_dir", None) or environment_dir()
    if prepare:
        return managed_tools.ensure(root, "simplefold2")
    return managed_tools.installed(root, "simplefold2")


def run_doctor_sample(python: Path, models: tuple[str, ...], weights: Path | None,
                      cuda_dir: Path | None, results: Path, live_msa: bool, extra=(), env_dir=None,
                      protenix=None) -> None:
    results = results.expanduser().resolve()
    results.mkdir(parents=True, exist_ok=True)
    root = Path(mkdtemp(prefix="sample-", dir=results))
    print(f"[INFO] Sample results and stage logs: {root}", flush=True)
    needs_msa = any(config.MODELS[model].supports_msa for model in models)
    if needs_msa:
        print("[INFO] Requesting sample alignments from the configured server." if live_msa else
              "[INFO] Using local sample alignments.", flush=True)
    else:
        print("[INFO] Sequence-only models selected. Skipping sample alignments.", flush=True)
    print("[INFO] Missing weights will be downloaded by the inference backend.", flush=True)
    command = [python, Path(__file__).with_name("workflow.py"), "--result-dir", root]
    if weights is not None:
        command.extend(["--weights-dir", weights])
    command.extend(extra)
    if cuda_dir is not None and protenix is None:
        command.extend(["--cuda-dir", cuda_dir])
    command.extend(["--model", *models])
    for role, sequence in config.DOCTOR_SAMPLE_CHAINS.items():
        fasta = root / f"{role}.fa"
        fasta.write_text(f">{role}\n{sequence}\n", encoding="ascii")
        if needs_msa and not live_msa:
            alignment_dir = root / config.RESULT_DIRS["msa"] / role
            alignment_dir.mkdir(parents=True)
            shutil.copyfile(fasta, alignment_dir / config.A3M_FILENAME)
    table = root / "pairs.tsv"
    table.write_text("\t".join(config.DOCTOR_SAMPLE_CHAINS.values()) + "\n", encoding="ascii")
    command.extend(["-i", table])
    env = dict(os.environ, STRUCTPPI_ENV_DIR=str(env_dir)) if env_dir else None
    if protenix is not None:
        env = dict(env or os.environ)
        env[config.PROTENIX_DIR_ENV] = str(protenix)
        if cuda_dir:
            env[config.CUDA_DIR_ENV] = str(cuda_dir)
    if subprocess.run(command, env=env).returncode:
        raise RuntimeError(f"Sample failed. See the msa, infer and score logs in {root}")
    scores = root / config.RESULT_DIRS["score"] / config.SCORES_FILENAME
    with scores.open(encoding="utf-8") as handle:
        rows = {row.get(""): row for row in csv.DictReader(handle)}
    for model in models:
        structure = root / config.RESULT_DIRS["infer"] / model / config.STRUCTURE_CIF
        score = rows.get(model, {}).get("ipsae")
        if not structure.is_file() or not structure.stat().st_size or not score or not math.isfinite(float(score)):
            raise RuntimeError(f"Missing structure or interface score for {model} in {root}")
    print(f"[OK] Sample inference and scoring passed for {', '.join(models)}: {scores}", flush=True)


def missing_sf2_weights(cache, model):
    """Inspect the recorded file sizes without importing the model or touching the network."""
    for name in (model, "simplefold2_confidence"):
        folder = Path(name).expanduser()
        if not folder.is_dir():
            folder = cache / name
        try:
            files = json.loads((folder / "export_metadata.json").read_text())["files"]
            if (not files or not (folder / "config.yaml").is_file()
                    or any((folder / file).stat().st_size != item["bytes"] for file, item in files.items())
                    or (any(file.startswith("model-") for file in files)
                        and not (folder / "model.safetensors.index.json").is_file())):
                yield name
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            yield name
    for key, (repo, revision) in config.SF2_LANGUAGE_MODELS.items():
        folder = (Path(os.environ[key]).expanduser() if os.getenv(key)
                  else config.hub_snapshot(cache, repo, revision))
        if not folder or not config.snapshot_ready(folder):
            yield repo


def doctor(args: argparse.Namespace, settings: dict | None = None) -> int:
    run_sample = settings is None and not args.quick
    if settings is None:
        settings = active_runtime(args.env_dir)
    models = selected_models(args.model or settings.get("models") or [config.DOCTOR_DEFAULT_MODEL])
    failed = []

    def report(label: str, ok: bool, detail: str) -> None:
        print(f"[{'OK' if ok else 'FAIL'}] {label}: {detail}")
        if not ok:
            failed.append(label)

    def check_command(label: str, command: list[str | Path] | None, missing: str) -> None:
        if command is None:
            report(label, False, missing)
            return
        ok, output = probe(command)
        report(label, ok, str(command[0]) if ok else command_error(output))

    python = Path(settings.get("python", sys.executable))
    print(f"Python: {python}\nModels: {', '.join(models)}", flush=True)
    check_command("Project Python dependencies", [python, "-B", "-c", CORE_PROBE], "")
    try:
        report("MSA HTTP client", True, " -> ".join(server_urls()) + " (use doctor --live-msa to test)")
    except ValueError as exc:
        report("MSA HTTP client", False, str(exc))

    prepare_crop = getattr(args, "with_crop", False)
    try:
        crop = crop_tools.resolve(args.env_dir or environment_dir(), prepare=prepare_crop)
        crop.validate()
        print(f"[OK] Crop (--crop): DISOPRED3 {crop.home}, dso_lib {crop.library}, PSI-BLAST {crop.psiblast}")
    except crop_tools.NotPrepared as exc:
        print(f"[INFO] Crop (--crop): {exc} will be installed on first use.")
    except (OSError, RuntimeError, ValueError) as exc:
        if prepare_crop:
            report("Crop (--crop)", False, str(exc))
        else:
            print(f"[WARN] Optional crop (--crop) unavailable: {exc}")

    override = args.cuda_dir or os.environ.get(config.CUDA_DIR_ENV)
    cuda_dir = configured_path(override or settings.get("cuda_dir"))
    protenix = (installed_protenix(args.env_dir or environment_dir())
                if not override and not config.PROTENIX_MODELS.isdisjoint(models) else None)
    backend = getattr(args, "backend", None) or os.getenv("STRUCTPPI_ESM_BACKEND") or settings.get("esm_backend", "cuda")
    use_python = backend == "python" and not config.ESMFOLD2_MODELS.isdisjoint(models)
    regular = tuple(m for m in models if not protenix or m not in config.PROTENIX_MODELS)
    binaries = selected_binaries(regular, backend)
    for name in binaries:
        binary = executable(cuda_dir / name if cuda_dir else name)
        check_command(name, [binary, "--help"] if binary else None,
                      "Install the project with python -m pip install . or provide --cuda-dir")
    if protenix or "protenix-mini" in models:
        directory = protenix or cuda_dir
        if directory is None and (binary := executable("cf-af3")):
            directory = binary.parent
        ok = bool(directory and supports_mini(directory))
        report("cf-af3 Protenix Mini", ok, str(directory) if ok else
               "Run structppi doctor create --model ptxm to build the Mini-enabled CUDA backend.")
    device_ok, message = cuda_driver()
    report("CUDA driver", device_ok, message)
    if binaries and device_ok and cuda_dir is not None and cuda_dir == pip_backend():
        supported = driver_cuda_version()
        report("LocalFold wheel driver compatibility", supported >= (13, 0),
               f"driver supports CUDA {supported[0]}.{supported[1]}; the wheel requires CUDA 13 or newer (NVIDIA driver 580+)")
    gpu_ok, message, gpus = gpu_information()
    if gpu_ok:
        for name, driver, cc, available, total in gpus:
            print(f"[INFO] GPU: {name}, driver {driver}, compute capability {cc}, {available}/{total} MiB free")
    report("NVIDIA GPU", gpu_ok, "supported GPU detected" if gpu_ok else message)
    if binaries or protenix:
        for name in ("curl", "gzip"):
            path = executable(name)
            report(name, path is not None, str(path) if path else "required for CUDA weight downloads")
        zstd = ctypes.util.find_library("zstd")
        try:
            if zstd is None:
                raise OSError("install the libzstd runtime library")
            ctypes.CDLL(zstd)
            report("libzstd", True, zstd)
        except OSError as exc:
            report("libzstd", False, str(exc))

    extra = []
    if config.SIMPLEFOLD2 in models:
        cache = config.sf2_cache(args)
        sf_python = simplefold2_python(args, settings, prepare=run_sample and not failed)
        if not sf_python and not (getattr(args, "simplefold2_python", None) or
                                  os.getenv("SIMPLEFOLD2_PYTHON") or settings.get("simplefold2_python")):
            print("[INFO] SimpleFold2 will be installed on first use. No files downloaded during this check.")
        else:
            managed = sf_python == managed_tools.installed(args.env_dir or environment_dir(), "simplefold2")
            check_command("Apple SimpleFold2", [sf_python, "-IB" if managed else "-B", "-c", SIMPLEFOLD2_PROBE] if sf_python else None,
                          "The configured SimpleFold2 interpreter is unavailable.")
            if not managed:
                extra.extend(["--simplefold2-python", sf_python])
        extra.extend(["--sf-model", getattr(args, "sf_model", config.SF2_VARIANTS["3b"])])
        if getattr(args, "offload_plm", False):
            extra.append("--offload-plm")
        if getattr(args, "cache_dir", None):
            extra.extend(["--cache-dir", args.cache_dir])

    if use_python or args.with_esm_python or args.esm_python or (args.model is None and "esm_python" in settings):
        esm_path = args.esm_python or os.environ.get("ESMFOLD2_PYTHON") or settings.get("esm_python")
        esm_python = executable(esm_path) if esm_path else python
        check_command("Python ESMFold2", [esm_python, "-B", "-c", ESM_PROBE] if esm_python else None,
                      "Run doctor create --with-esm-python or provide --esm-python")
        if use_python and esm_python:
            extra.extend(["--backend", "python", "--esm-python", esm_python])
            for name in ("esm_model", "esmc", "ccd", "esm_cache_dir"):
                if value := getattr(args, name, None):
                    extra.extend(["--" + name.replace("_", "-"), value])

    weights = config.weights_dir(args.weights_dir, args.env_dir)
    ancestor = next(path for path in (weights, *weights.parents) if path.is_dir())
    print(f"[INFO] Weights cache: {weights}, {shutil.disk_usage(ancestor).free / (1024 ** 3):.1f} GiB free")
    for model in models:
        files = config.MODELS[model].weight_files
        if model in config.ESMFOLD2_MODELS and use_python:
            sources = config.esm_sources(weights, getattr(args, "esm_model", None) or config.MODELS[model].python_model,
                                         getattr(args, "esmc", None), getattr(args, "ccd", None))
            print(f"[INFO] {model} Python checkpoints: {sources[0]}, {sources[1] or 'model default'}")
            continue
        if model == config.SIMPLEFOLD2:
            name = getattr(args, "sf_model", config.SF2_VARIANTS["3b"])
            print(f"[INFO] SimpleFold2 cache: {cache} ({name})")
            missing = list(missing_sf2_weights(cache, name))
            if missing:
                print(f"[WARN] {model}: missing or incomplete weights: {', '.join(missing)}")
            else:
                print(f"[OK] {model}: weight files found")
            continue
        cached = all((weights / filename).is_file() and (weights / filename).stat().st_size > 0 for filename in files)
        if cached:
            print(f"[OK] {model}: weight files found")
        else:
            print(f"[WARN] {model}: weights needed on first inference")
    if failed:
        print(f"Environment check failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    if run_sample:
        run_doctor_sample(python, models, weights if args.weights_dir else None, cuda_dir, args.result_dir,
                          args.live_msa, extra, args.env_dir, protenix)
    else:
        print("Local dependency checks passed. Run doctor without --quick for a GPU sample.")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    action = args.pop(0)
    if action == "doctor" and args[:1] == ["create"]:
        action = args.pop(0)
    if action in config.CREATE_ALIASES:
        action = "create"
    if action == "update":
        parser = cli.command_parser("update", "从 GitHub main 分支更新当前 Python 环境中的 structppi")
        parser.add_argument("--with-esm-python", action="store_true", help=argparse.SUPPRESS)
        parser.add_argument("--with-bench", action="store_true", help=argparse.SUPPRESS)
        options = parser.parse_args(args)
        try:
            update_package(options.with_esm_python, with_bench=options.with_bench)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            parser.exit(1, f"update: {exc}\n")
        return 0
    description = ("创建并验证本地运行环境" if action == "create" else
                   "检查本地依赖和可选裁剪组件，默认再运行 GPU 推理和评分样例")
    command = "doctor create" if action == "create" else action
    parser = cli.command_parser(command, description)
    parser.add_argument("--env-dir", type=Path, metavar="DIR", help="指定受管环境目录")
    parser.add_argument("--cuda-dir", help=argparse.SUPPRESS)
    model_default = "预装模型" if action == "create" else f"已配置的模型，未配置时使用 {config.DOCTOR_DEFAULT_MODEL}"
    cli.add_models(parser, default=model_default)
    parser.add_argument("--simplefold2-python", help=argparse.SUPPRESS)
    parser.add_argument("--backend", choices=("cuda", "python"), help=argparse.SUPPRESS)
    parser.add_argument("--esm-python", help=argparse.SUPPRESS)
    parser.add_argument("--with-esm-python", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--weights-dir", type=Path, metavar="DIR", help=config.WEIGHTS_HELP)
    cli.add_sf2_version(parser)
    if action == "create":
        parser.add_argument("--skip-weights", action="store_true", help="仅安装运行环境，等首次推理时再下载权重")
        parser.add_argument("--with-crop", action="store_true", help="提前准备裁剪组件，默认在首次裁剪时准备")
    else:
        parser.add_argument("--esm-model", help=argparse.SUPPRESS)
        parser.add_argument("--esmc", help=argparse.SUPPRESS)
        parser.add_argument("--ccd", help=argparse.SUPPRESS)
        parser.add_argument("--esm-cache-dir", help=argparse.SUPPRESS)
        parser.add_argument("--offload-plm", action="store_true", help=argparse.SUPPRESS)
        parser.add_argument("--cache-dir", type=Path, help=argparse.SUPPRESS)
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument("--quick", action="store_true", help="完成本地检查后退出，跳过样例推理和权重下载")
        mode.add_argument("--live-msa", action="store_true", help="将样例序列提交到 MSA 服务器生成比对")
        parser.add_argument("-o", "--output", "--result-dir", dest="result_dir", type=Path, metavar="DIR",
                            default=Path(config.DOCTOR_RESULTS_DIR), help="存放样例和日志的目录，默认 %(default)s")
    options = parser.parse_args(args)
    if options.backend == "python":
        if options.model is None:
            options.model = ["esmfold2"]
        if config.ESMFOLD2_MODELS.isdisjoint(config.selected_models(options.model)):
            parser.error("--backend python requires esmfold2")
    if options.env_dir is not None:
        options.env_dir = options.env_dir.expanduser().resolve()
    elif action == "create":
        options.env_dir = environment_dir()
    try:
        return create(options) if action == "create" else doctor(options)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{action}: {exc}\n")
