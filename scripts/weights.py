"""Install the files each backend actually loads, without starting inference."""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

if __package__:
    from . import cli_options, config, environment
else:
    import cli_options
    import config
    import environment


def write_marker(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(value)
            handle.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def remember(directory, env_dir):
    """Persist a successful explicit choice independently of the managed Python runtime."""
    write_marker(env_dir / config.WEIGHTS_FILE, str(directory) + "\n")


def reuse(source, target):
    """Import a complete legacy file without moving it or linking outside the new root."""
    if target.exists() or not source.is_file() or not source.stat().st_size:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.name != ".source" and source.suffix != ".json":
        try:
            os.link(source.resolve(), target)
            return
        except FileExistsError:
            return
        except OSError:
            pass  # Different filesystems and restricted hard links require a copy.
    with NamedTemporaryFile(dir=target.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            with source.open("rb") as src:
                shutil.copyfileobj(src, out, 4 << 20)
            out.flush()
            if not target.exists() and not target.is_symlink():
                tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)


def native_fetcher(directory):
    if directory:
        for relative in ("cf-fetch", "cpp/featurise/fetch-weights", "fetch-weights"):
            if path := environment.executable(Path(directory) / relative):
                return path
    if path := environment.executable("cf-fetch"):
        return path
    raise RuntimeError("Cannot find cf-fetch or fetch-weights. Install LocalFold or run structppi doctor create.")


def install_mini(root, spec):
    """The stock LocalFold wheel lacks the project's Mini entry in cf-fetch."""
    target = root / spec.weight_files[0]
    target.parent.mkdir(parents=True, exist_ok=True)
    url = spec.source.replace("/tree/", "/resolve/") + "/" + target.name
    marker = target.parent / ".source"

    def verified(path):
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest() == config.PROTENIX_MINI_SHA256

    with (target.parent / ".fetch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.is_file() or not verified(target):
            with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
                temp = Path(handle.name)
            try:
                subprocess.run(["curl", "-fL", "--retry", "3", "--output", temp, url], check=True)
                if not verified(temp):
                    raise RuntimeError(f"SHA-256 mismatch for {target.name}")
                # The native reader trusts .raw/done even after a compressed file changes.
                raw = target.with_name(target.name + ".raw")
                if raw.is_dir():
                    raw.rename(temp.with_suffix(".previous-raw"))
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
        # LocalFold compares the full URL byte for byte, without a trailing newline.
        if not marker.is_file() or marker.read_text() != url:
            write_marker(marker, url)


def native_install(model, root, directory):
    spec = config.MODELS[model]
    legacy = Path.home() / ".cache/localfold"
    for folder in {Path(name).parent for name in spec.weight_files}:
        # Never combine files from different revisions in an existing bundle.
        if (root / folder).exists():
            continue
        names = [Path(name) for name in spec.weight_files if Path(name).parent == folder]
        if all((legacy / name).is_file() for name in names):
            for name in [*names, folder / ".source"]:
                reuse(legacy / name, root / name)
    if model == "protenix-mini":
        install_mini(root, spec)
    else:
        subprocess.run([native_fetcher(directory), f"--weights-dir={root}", spec.checkpoint], check=True)
    missing = [name for name in spec.weight_files if not (root / name).is_file() or not (root / name).stat().st_size]
    if missing:
        raise RuntimeError(f"{model} download incomplete: {', '.join(missing)}")


def hub_install(python, root, repo, revision=None, *, ccd=False):
    patterns = ("ccd.pkl",) if ccd else ("*.safetensors", "*.json")

    def ready():
        folder = config.hub_snapshot(root, repo, revision)
        if folder is None:
            return False
        if ccd:
            return (folder / "ccd.pkl").is_file() and (folder / "ccd.pkl").stat().st_size > 0
        return config.snapshot_ready(folder)

    if ready():
        return
    if revision:
        subdir = Path("models--" + repo.replace("/", "--")) / "snapshots" / revision
        hub = Path(os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE")
                   or Path(os.getenv("HF_HOME") or "~/.cache/huggingface") / "hub").expanduser()
        for pattern in patterns:
            for path in (hub / subdir).glob(pattern):
                reuse(path, root / subdir / path.name)
        if ready():
            return
    # The backend interpreter owns huggingface_hub. The core CLI need not import torch or transformers.
    code = ("import json, sys; from huggingface_hub import snapshot_download; "
            "print(snapshot_download(**json.loads(sys.argv[1])))")
    options = dict(repo_id=repo, revision=revision, cache_dir=str(root), allow_patterns=list(patterns))
    subprocess.run([python, "-EB", "-c", code, json.dumps(options)], check=True,
                   env={**os.environ, **config.hub_environment(root)})
    if not ready():
        raise RuntimeError(f"Incomplete checkpoint for {repo} in {root}")


def simplefold_install(args, settings, root):
    python = environment.simplefold2_python(args, settings, prepare=True)
    if not python:
        raise RuntimeError("Cannot execute SimpleFold2 Python.")
    model = args.sf_model
    for name in (model, "simplefold2_confidence"):
        if name in (*config.SF2_VARIANTS.values(), "simplefold2_confidence") and not (root / name).exists():
            legacy = Path.home() / ".cache/simplefold2" / name
            for path in legacy.glob("*.safetensors*"):
                if path.suffix in (".safetensors", ".json"):
                    reuse(path, root / name / path.name)
    command = ("import sys; from simplefold2.model.sf2 import resolve_model_dir; "
               "from simplefold2.confidence.scorer import DEFAULT_CONFIDENCE_MODEL; "
               "print([str(resolve_model_dir(n, cache_dir=sys.argv[1])) "
               "for n in (sys.argv[2], DEFAULT_CONFIDENCE_MODEL)])")
    subprocess.run([python, "-EB", "-c", command, str(root), model], check=True,
                   env={**os.environ, **config.hub_environment(root)})
    for key, (repo, revision) in config.SF2_LANGUAGE_MODELS.items():
        if not os.getenv(key):
            hub_install(python, root, repo, revision)


def install(args, settings, models):
    env_dir = args.env_dir or environment.environment_dir()
    root = config.weights_dir(args.weights_dir, env_dir)
    print(f"Weights directory: {root}", flush=True)
    root.mkdir(parents=True, exist_ok=True)
    cuda = getattr(args, "cuda_dir", None) or os.getenv(config.CUDA_DIR_ENV)
    native = None if cuda else environment.installed_protenix(env_dir)
    backend = args.backend or os.getenv("STRUCTPPI_ESM_BACKEND") or settings.get("esm_backend", "cuda")
    esm_python = (getattr(args, "esm_python", None) or os.getenv("ESMFOLD2_PYTHON")
                  or settings.get("esm_python") or settings.get("python", sys.executable))
    with (root / ".structppi-install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for model in models:
            print(f"Installing {model}", flush=True)
            if model == config.SIMPLEFOLD2:
                simplefold_install(args, settings, config.sf2_cache(args))
            elif model in config.ESMFOLD2_MODELS and backend == "python":
                repo = config.MODELS[model].python_model
                hub_install(esm_python, root, repo, config.ESM_PYTHON_REVISIONS.get(repo))
            else:
                directory = native if native and model in config.PROTENIX_MODELS else cuda or settings.get("cuda_dir")
                native_install(model, root, directory)
                if model == "protenix-mini" and not (directory and environment.supports_mini(Path(directory))):
                    print("Mini weights installed. Before inference run structppi doctor create --model ptxm.")
        if backend == "python" and not config.ESMFOLD2_MODELS.isdisjoint(models):
            hub_install(esm_python, root, *config.SF2_LANGUAGE_MODELS["SIMPLEFOLD2_ESMC"])
            repo = config.ESMFOLD2_PYTHON_MODEL
            hub_install(esm_python, root, repo, config.ESM_PYTHON_REVISIONS[repo], ccd=True)
    if args.weights_dir:
        remember(root, env_dir)
    print(f"Installed weights in {root}", flush=True)


def add_install_parser(subparsers):
    parser = subparsers.add_parser("install", help="下载模型权重并记住目录",
                                   formatter_class=cli_options.CommandHelp, epilog=cli_options.examples("models install"))
    cli_options.add_models(parser, required=True)
    cli_options.add_sf2_version(parser)
    parser.add_argument("--weights-dir", type=Path, metavar="DIR", help=config.WEIGHTS_HELP + "。安装成功后记住此路径")
    parser.add_argument("--backend", choices=("cuda", "python"), help="ESMFold2 后端")
    parser.set_defaults(env_dir=None)
    return parser


def run_install(args, parser):
    try:
        settings = environment.active_runtime() or {"python": sys.executable}
        install(args, settings, config.selected_models(args.model))
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"models install: {exc}\n")
    return 0
