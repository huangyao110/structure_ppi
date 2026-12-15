"""On-demand, versioned tools isolated from StructPPI's interpreter and each other."""

import fcntl
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

if __package__:
    from . import config
else:
    import config


# Only the package specification and Python ABI affect this cache. A CLI-only
# upgrade should reuse the runtime, and a failed upgrade must leave it intact.
PYTHON = "3.12"
SF2_IMPORTS = (
    "import torch, atomworks, esm, E1; from simplefold2 import cli; "
    "from simplefold2.confidence import scorer; from simplefold2.model import sampler, sf2"
)
PACKAGES = {
    "simplefold2": (config.SF2_PACKAGE, SF2_IMPORTS),
    "dockq": ("DockQ==2.1.3", "import DockQ.DockQ"),
}


def runtime_dir(root, tool):
    recipe = f"{PYTHON}\n{PACKAGES[tool][0]}"
    return Path(root) / "tools" / tool / hashlib.sha256(recipe.encode()).hexdigest()[:16]


def installed(root, tool):
    folder = runtime_dir(root, tool)
    python = folder / "bin/python"
    if (folder / ".ready").is_file() and os.access(python, os.X_OK):
        return python
    return None


def uv_binary():
    try:
        from uv import find_uv_bin

        return find_uv_bin()
    except (ImportError, FileNotFoundError):
        binary = shutil.which("uv")
        if binary:
            return binary
        raise RuntimeError("The StructPPI installation is missing uv. Reinstall or update structppi.") from None


def ensure(root, tool):
    """Serialize the first install across GPU replicas. Publish only after an import check."""
    folder = runtime_dir(root, tool)
    package, imports = PACKAGES[tool]
    folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (folder.parent / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ready = installed(root, tool)
        if ready:
            return ready
        # A missing interpreter invalidates the marker even if the new venv
        # is created successfully and a subsequent download fails.
        (folder / ".ready").unlink(missing_ok=True)
        uv = uv_binary()
        print(f"Preparing {tool} for first use in {folder}", file=sys.stderr, flush=True)
        env = dict(os.environ, PYTHONNOUSERSITE="1")
        for name in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "UV_SYSTEM_PYTHON"):
            env.pop(name, None)
        env.setdefault("UV_HTTP_TIMEOUT", "180")
        env.setdefault("UV_HTTP_RETRIES", "6")
        python = folder / "bin/python"
        try:
            if not python.is_file():
                subprocess.run(
                    [uv, "venv", "--python", PYTHON, "--allow-existing", str(folder)], env=env, check=True
                )
            subprocess.run([uv, "pip", "install", "--python", str(python), package], env=env, check=True)
            subprocess.run([python, "-IB", "-c", imports], env=env, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(
                f"Could not prepare {tool}. Retry the same command after checking the install log. {exc}"
            ) from exc
        (folder / ".ready").touch()
        return python
