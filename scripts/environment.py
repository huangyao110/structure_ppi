"""Install or diagnose the local structure_ppi runtime."""

import argparse
import csv
import ctypes
import ctypes.util
import fcntl
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile


PROJECT_DIR = Path(__file__).resolve().parents[1]
CUDA_REPOSITORY = "https://github.com/sokrypton/colabfold-cuda.git"
CUDA_REVISION = "d136a12e8f5b71f02815318601f29fe069fb5177"
CUDA_BINARIES = ("cf-af2", "cf-af3", "cf-ef2")
MODELS = {
    "opendde-v2": ("cf-af3", "opendde_v2"),
    "mol-1": ("cf-af3", "mol1"),
    "af2": ("cf-af2", "model_1_multimer_v3"),
    "esmfold2": ("cf-ef2", "ef2"),
    "boltz-2": ("cf-af3", "boltz2"),
}
CORE_PACKAGES = ("biopython", "numpy", "pandas", "tqdm", "matplotlib", "seaborn")
CORE_PROBE = "import Bio, numpy, pandas, tqdm, matplotlib, seaborn"
ESM_PROBE = (
    "import sys; assert sys.version_info[:2] == (3, 12), 'Python 3.12 required'; "
    "from scripts.esmfold2_common import import_esm; a = import_esm(); "
    "required = ('from_pretrained', 'load_esmc', '_compute_lm_hidden_states', 'set_chunk_size'); "
    "assert all(hasattr(a['ESMFold2Model'], name) for name in required), 'ESMFold2 model API unavailable'"
)
WEIGHT_FILES = {
    "af2": tuple(f"model-multimer/weights-{index:02d}.int5.bin" for index in range(8)) + ("model-multimer/manifest.json",),
    "opendde-v2": ("af3am-opendde_v2/opendde_v2.int8.bin.zst",),
    "mol-1": ("af3am-mol1/mol1.int8.bin.zst",),
    "esmfold2": ("af3am-esmfold2/esmfold2.bin.zst", "af3am-esmfold2/esmfold2.lm.npz", "af3am-esmc/esmc.bin.zst"),
    "boltz-2": ("af3am-boltz2/boltz2.int8.bin.zst",),
}


def environment_dir() -> Path:
    selected = os.environ.get("STRUCTPPI_ENV_DIR")
    if selected:
        return Path(selected).expanduser().resolve()
    data_dir = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    return (data_dir / "structppi-tools").expanduser().resolve()


def read_runtime(root: Path) -> dict:
    try:
        settings = json.loads((root / "runtime.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    keys = ("python", "protenix", "cuda_dir")
    if not isinstance(settings, dict) or any(
        not isinstance(settings.get(key), str) or not Path(settings[key]).is_absolute() for key in keys
    ):
        raise ValueError(f"Invalid environment configuration: {root / 'runtime.json'}")
    if "esm_python" in settings and (not isinstance(settings["esm_python"], str) or not Path(settings["esm_python"]).is_absolute()):
        raise ValueError(f"Invalid ESMFold2 interpreter: {root / 'runtime.json'}")
    if "models" in settings:
        models = settings["models"]
        if not isinstance(models, list) or not models or any(not isinstance(model, str) or model not in MODELS for model in models):
            raise ValueError(f"Invalid CUDA models: {root / 'runtime.json'}")
    return settings


def apply_runtime(command: str) -> None:
    settings = read_runtime(environment_dir())
    if not settings:
        return
    interpreter = settings.get("esm_python") if command.startswith("esmfold2-") else settings["python"]
    os.environ.setdefault("STRUCTPPI_PROTENIX", settings["protenix"])
    os.environ.setdefault("COLABFOLD_CUDA_DIR", settings["cuda_dir"])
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


def conda_executable(env_name: str, program: str) -> Path | None:
    candidates = [Path(sys.base_prefix), Path.home() / "miniconda3", Path.home() / "miniforge3"]
    if os.environ.get("CONDA_PREFIX"):
        prefix = Path(os.environ["CONDA_PREFIX"])
        candidates.insert(0, prefix.parent.parent if prefix.parent.name == "envs" else prefix)
    for base in dict.fromkeys(candidates):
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


def install_command(command: list[str | Path], cwd: Path | None = None) -> None:
    print(f"+ {shlex.join(map(str, command))}", flush=True)
    subprocess.run(command, cwd=cwd, check=True)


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


def choose_protenix(explicit: str | None, settings: dict[str, str], root: Path) -> Path:
    requested = explicit or os.environ.get("STRUCTPPI_PROTENIX")
    candidates = [requested] if requested else [
        settings.get("protenix"), root / "protenix/bin/protenix", "protenix", conda_executable("protenix", "protenix"),
    ]
    for candidate in candidates:
        path = executable(candidate)
        if path and probe([path, "msa", "--help"])[0]:
            print(f"[OK] Protenix: {path}")
            return path
    if requested:
        raise RuntimeError(f"Protenix 'msa --help' failed: {requested}")
    python = executable("python3.11") or executable("python3.12") or Path(sys.executable)
    root = root / "protenix"
    install_venv(root, python, ("protenix==2.0.0",), "from runner.batch_inference import protenix_cli")
    path = root / "bin/protenix"
    ok, detail = probe([path, "msa", "--help"])
    if not ok:
        raise RuntimeError(f"Protenix MSA CLI failed: {command_error(detail)}")
    return path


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
    python = executable("python3.12")
    if python is None:
        raise RuntimeError("Install Python 3.12 or provide --esm-python for the Python ESMFold2 commands")
    return install_venv(root / "esmfold2", python, (*CORE_PACKAGES, "esm==3.4.1.post1"), ESM_PROBE)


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


def build_cuda(root: Path, cuda_toolkit: str | None, binaries: tuple[str, ...]) -> Path:
    gpus_ok, message, gpus = gpu_information()
    if not gpus_ok:
        raise RuntimeError(f"Cannot build colabfold-cuda: {message}")
    missing = [name for name in ("git", "bash", "g++", "nvcc") if executable(name) is None]
    if missing:
        raise RuntimeError(f"CUDA build tools missing: {', '.join(missing)}")
    nvcc_ok, output = probe(["nvcc", "--version"], timeout=10)
    version = re.search(r"release (\d+)\.(\d+)", output)
    if not nvcc_ok or version is None:
        raise RuntimeError("Could not determine the CUDA toolkit version")
    toolkit_version = tuple(map(int, version.groups()))
    if toolkit_version < (12, 0) or (
        any(int(gpu[2].split(".")[0]) >= 10 for gpu in gpus) and toolkit_version < (12, 8)
    ):
        raise RuntimeError("colabfold-cuda requires CUDA 12 or newer, and CUDA 12.8 or newer on Blackwell")

    if not (root / ".git").is_dir():
        install_command(["git", "init", "--quiet", root])
        install_command(["git", "remote", "add", "origin", CUDA_REPOSITORY], cwd=root)
    ok, origin = probe(["git", "-C", root, "remote", "get-url", "origin"])
    if not ok or origin != CUDA_REPOSITORY:
        raise RuntimeError(f"Unexpected Git remote in {root}; use --cuda-dir for your own checkout")
    _, revision = probe(["git", "-C", root, "rev-parse", "HEAD"])
    if revision != CUDA_REVISION:
        install_command(["git", "fetch", "--depth", "1", "origin", CUDA_REVISION], cwd=root)
        install_command(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=root)
    install_command(["git", "submodule", "update", "--init", "--recursive", "--depth", "1"], cwd=root)
    command = ["bash", "build.sh", *(name.removeprefix("cf-") for name in binaries)]
    if cuda_toolkit:
        command.append(f"--cuda-home={cuda_toolkit}")
    install_command(command, cwd=root)
    return root


def choose_cuda(explicit: str | None, settings: dict[str, str], root: Path, binaries: tuple[str, ...]) -> Path:
    requested = configured_path(explicit or os.environ.get("COLABFOLD_CUDA_DIR"))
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
    return build_cuda(root / "colabfold-cuda", os.environ.get("CUDA_HOME"), binaries)


def selected_models(requested: list[str] | None) -> tuple[str, ...]:
    return tuple(MODELS) if not requested or "all" in requested else tuple(dict.fromkeys(requested))


def selected_binaries(models: tuple[str, ...]) -> tuple[str, ...]:
    needed = {MODELS[model][0] for model in models}
    return tuple(binary for binary in CUDA_BINARIES if binary in needed)


def write_runtime(root: Path, settings: dict) -> None:
    with NamedTemporaryFile(dir=root, delete=False, mode="w", encoding="utf-8") as handle:
        temporary = Path(handle.name)
        try:
            json.dump(settings, handle, indent=2)
            handle.write("\n")
            handle.flush()
            temporary.replace(root / "runtime.json")
        finally:
            temporary.unlink(missing_ok=True)


def check(args: argparse.Namespace) -> int:
    root = args.env_dir
    root.mkdir(parents=True, exist_ok=True)
    print(f"Environment directory: {root}", flush=True)
    with (root / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = read_runtime(root)
        python = install_venv(root / "venv", Path(sys.executable), CORE_PACKAGES, CORE_PROBE)
        protenix = choose_protenix(args.protenix, previous, root)
        models = selected_models(args.model)
        cuda_dir = choose_cuda(args.cuda_dir, previous, root, selected_binaries(models))
        settings = dict(python=str(python), protenix=str(protenix), cuda_dir=str(cuda_dir))
        settings["models"] = list(models)
        if args.with_esm_python or args.esm_python or args.model is None:
            settings["esm_python"] = str(choose_esm(args.esm_python, previous, root))
        elif "esm_python" in previous:
            settings["esm_python"] = previous["esm_python"]
        write_runtime(root, settings)
    print(f"Saved environment settings to {root / 'runtime.json'}")
    return doctor(args)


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


def doctor(args: argparse.Namespace) -> int:
    root = args.env_dir
    settings = read_runtime(root)
    models = selected_models(args.model or settings.get("models"))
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

    print(f"Environment directory: {root}")
    python = Path(settings.get("python", sys.executable))
    check_command("Project Python dependencies", [python, "-B", "-c", CORE_PROBE], "Run check to install a Python environment")
    protenix_path = args.protenix or os.environ.get("STRUCTPPI_PROTENIX") or settings.get("protenix")
    protenix = executable(protenix_path) if protenix_path else executable("protenix") or conda_executable("protenix", "protenix")
    check_command("Protenix MSA", [protenix, "msa", "--help"] if protenix else None, "Run check or provide --protenix")

    cuda_dir = configured_path(args.cuda_dir or os.environ.get("COLABFOLD_CUDA_DIR") or settings.get("cuda_dir"))
    for name in selected_binaries(models):
        binary = executable(cuda_dir / name if cuda_dir else name)
        check_command(name, [binary, "--help"] if binary else None, "Run check or provide --cuda-dir")
    device_ok, message = cuda_driver()
    report("CUDA driver", device_ok, message)
    gpu_ok, message, gpus = gpu_information()
    if gpu_ok:
        for name, driver, cc, available, total in gpus:
            print(f"[INFO] GPU: {name}, driver {driver}, compute capability {cc}, {available}/{total} MiB free")
    report("NVIDIA GPU", gpu_ok, "supported GPU detected" if gpu_ok else message)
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

    if args.with_esm_python or args.esm_python or (args.model is None and ("models" not in settings or "esm_python" in settings)):
        esm_path = args.esm_python or settings.get("esm_python")
        esm_python = executable(esm_path) if esm_path else conda_executable("esmfold2", "python") or Path(sys.executable)
        check_command("Python ESMFold2", [esm_python, "-B", "-c", ESM_PROBE] if esm_python else None,
                      "Run check --with-esm-python or provide --esm-python")

    weights = (args.weights_dir or Path.home() / ".cache/localfold").expanduser().resolve()
    ancestor = next(path for path in (weights, *weights.parents) if path.is_dir())
    print(f"[INFO] Weights cache: {weights}, {shutil.disk_usage(ancestor).free / (1024 ** 3):.1f} GiB free")
    for model in models:
        files = WEIGHT_FILES[model]
        cached = all((weights / filename).is_file() and (weights / filename).stat().st_size > 0 for filename in files)
        if cached:
            print(f"[OK] {model}: weight files found")
        else:
            print(f"[WARN] {model}: weights needed on first inference")
    print("[INFO] No MSA request or model inference was launched. GPU memory needs depend on the model and input.")
    if failed:
        print(f"Environment check failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    print("Local environment checks passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    action = args.pop(0)
    parser = argparse.ArgumentParser(prog=f"main.py {action}", description=__doc__)
    parser.add_argument("--env-dir", type=Path, default=environment_dir(), help="Directory for the managed environment")
    parser.add_argument("--cuda-dir", help="Use an existing built colabfold-cuda checkout")
    model_default = "all CUDA models and Python ESMFold2" if action == "check" else "models saved by check, or the full environment"
    parser.add_argument("--model", choices=(*MODELS, "all"), action="append",
                        help=f"Select CUDA models (repeatable). Default: {model_default}")
    parser.add_argument("--protenix", help="Use an existing Protenix executable")
    parser.add_argument("--esm-python", help="Use an existing Python 3.12 ESMFold2 environment")
    parser.add_argument("--with-esm-python", action="store_true", help="Include the standalone Python ESMFold2 environment")
    parser.add_argument("--weights-dir", type=Path, help="Check a specific colabfold-cuda weights cache")
    options = parser.parse_args(args)
    options.env_dir = options.env_dir.expanduser().resolve()
    try:
        return check(options) if action == "check" else doctor(options)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{action}: {exc}\n")
