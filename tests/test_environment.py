import argparse
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import environment
from main import run_subcommand


@pytest.mark.parametrize("installed, flags, package, expected_options", [
    (["old", "latest", "latest"], [], "structppi", [["--upgrade"]]),
    (["old", "old", "latest"], [], "structppi", [["--upgrade"], ["--force-reinstall", "--no-deps"]]),
    (["latest"], [], "structppi", []),
    (["latest", "latest", "latest"], ["--with-esm-python"], "structppi[esm-python]", [["--upgrade"]]),
    (["latest", "latest", "latest"], ["--with-bench"], "structppi[bench]", [["--upgrade"]]),
    (["old", "latest", "latest"], ["--with-esm-python", "--with-bench"],
     "structppi[bench,esm-python]", [["--upgrade"]]),
])
def test_update_installs_remote_commit_in_current_python(monkeypatch, installed, flags, package, expected_options):
    commit = "a" * 40
    states = iter(installed)
    repo = f"{environment.config.PROJECT_URL}.git"
    ref = f"refs/heads/{environment.config.UPDATE_BRANCH}"

    def git_command(command, **kwargs):
        assert command == ["git", "ls-remote", "--exit-code", repo, ref]
        return f"{commit}\t{ref}\n"

    def direct_url(name):
        assert name == "structppi"
        state = next(states)
        record = '{"vcs_info":{"commit_id":"%s"}}' % commit if state == "latest" else None
        return SimpleNamespace(read_text=lambda filename: record)

    calls = []
    monkeypatch.setattr(environment.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(environment.subprocess, "check_output", git_command)
    monkeypatch.setattr(environment.metadata, "distribution", direct_url)
    monkeypatch.setattr(environment.metadata, "version", lambda name: "0.2.0")
    monkeypatch.setattr(environment, "install_command", calls.append)
    monkeypatch.setattr(environment, "apply_runtime", lambda cmd: pytest.fail("update switched environments"))
    assert run_subcommand("update", flags) == 0
    assert calls == [
        [sys.executable, "-m", "pip", "install", *options, f"{package} @ git+{repo}@{commit}"]
        for options in expected_options
    ]


def test_update_without_pip(monkeypatch):
    commit = "e" * 40
    ref = f"refs/heads/{environment.config.UPDATE_BRANCH}"
    states = iter([None, None, commit])
    calls = []
    monkeypatch.setattr(environment.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(environment.managed_tools, "uv_binary", lambda: "uv")
    monkeypatch.setattr(environment.subprocess, "check_output", lambda *a, **kw: f"{commit}\t{ref}\n")
    monkeypatch.setattr(environment, "installed_commit", lambda: next(states))
    monkeypatch.setattr(environment.metadata, "version", lambda name: "0.10.0")
    monkeypatch.setattr(environment, "install_command", calls.append)
    environment.update_package(False)
    assert calls[0][:-1] == ["uv", "pip", "install", "--python", sys.executable, "--upgrade"]
    assert calls[1][5:-1] == ["--reinstall", "--no-deps"]


def test_pip_install_uses_active_environment_over_old_default(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.delenv("STRUCTPPI_ENV_DIR", raising=False)
    root = environment.environment_dir()
    root.mkdir()
    saved = {"python": "/old/venv/bin/python", "cuda_dir": "/old/cuda"}
    environment.write_runtime(root, saved)
    monkeypatch.setitem(sys.modules, "localfold", SimpleNamespace(BIN="/active/localfold/bin"))
    assert environment.active_runtime() == {"python": sys.executable, "cuda_dir": "/active/localfold/bin"}
    assert environment.active_runtime(root) == saved


def test_doctor_checks_selected_runtime_without_installing(tmp_path, monkeypatch, capsys):
    env_dir = tmp_path / "uninstalled"
    cuda = tmp_path / "cuda"
    cuda.mkdir()
    for name in ("cf-af2", "cf-af3"):
        binary = cuda / name
        binary.touch(mode=0o755)

    calls = []

    def probe(command, timeout=30):
        calls.append(tuple(map(str, command)))
        if command[0] == "nvidia-smi":
            return True, "GPU, 595.84, 12.0, 7000, 32000"
        return True, ""

    monkeypatch.setattr(environment, "probe", probe)
    monkeypatch.setattr(environment, "cuda_driver", lambda: (True, "one device"))
    monkeypatch.setattr(environment.ctypes.util, "find_library", lambda name: "libzstd.so.1")
    options = argparse.Namespace(
        env_dir=env_dir, cuda_dir=str(cuda),
        esm_python=sys.executable, weights_dir=tmp_path / "weights", model=["all"], with_esm_python=False,
        quick=False,
    )
    assert environment.doctor(options) == 1
    assert (str(cuda / "cf-af2"), "--help") in calls
    captured = capsys.readouterr()
    assert "[FAIL] cf-ef2" in captured.out
    assert "7000/32000 MiB free" in captured.out
    assert not env_dir.exists()


def test_check_and_doctor_can_use_an_af2_only_environment(tmp_path, monkeypatch, capsys):
    env_dir = tmp_path / "runtime"
    cuda = tmp_path / "cuda"
    cuda.mkdir()
    (cuda / "cf-af2").touch(mode=0o755)
    checked = []

    def probe(command, timeout=30):
        checked.append(tuple(map(str, command)))
        return True, ""

    def unexpected(*args):
        raise AssertionError("The AF2 profile should reuse its CUDA binary without a Python ESMFold2 environment")

    monkeypatch.setattr(environment, "probe", probe)
    monkeypatch.setattr(environment, "install_venv", lambda *args: Path(sys.executable))
    monkeypatch.setattr(environment, "cuda_build_compiler", unexpected)
    monkeypatch.setattr(environment, "build_cuda", unexpected)
    monkeypatch.setattr(environment, "choose_esm", unexpected)
    monkeypatch.setattr(environment, "cuda_driver", lambda: (True, "one device"))
    monkeypatch.setattr(environment, "gpu_information", lambda: (True, "ready", []))
    monkeypatch.setattr(environment.ctypes.util, "find_library", lambda name: "libzstd.so.1")

    install = ["create", "--skip-weights", "--env-dir", str(env_dir), "--model", "af2", "--cuda-dir", str(cuda)]
    assert environment.main(install) == 0
    assert "esm_python" not in environment.read_runtime(env_dir)
    assert environment.main(["doctor", "--env-dir", str(env_dir), "--quick"]) == 0
    assert (str(cuda / "cf-af2"), "--help") in checked
    output = capsys.readouterr().out
    assert "cf-af3" not in output and "cf-ef2" not in output and "Python ESMFold2" not in output


def test_saved_runtime_keeps_explicit_backend_override(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(tmp_path))
    monkeypatch.setenv("COLABFOLD_CUDA_DIR", "/user/cuda")
    settings = dict(
        python=str(tmp_path / "venv/bin/python"), esm_python=str(tmp_path / "esmfold2/bin/python"),
        cuda_dir=str(tmp_path / "cuda"),
    )
    environment.write_runtime(tmp_path, settings)
    selected = []
    monkeypatch.setattr(environment.os, "execv", lambda path, args: selected.append((path, args)))
    monkeypatch.setattr(sys, "argv", ["main.py", "run", "--help"])

    environment.apply_runtime("run")
    assert selected[0][0] == settings["python"]
    assert selected[0][1][-2:] == ["run", "--help"]
    assert environment.os.environ["COLABFOLD_CUDA_DIR"] == "/user/cuda"
    environment.apply_runtime("esmfold2-fold")
    assert Path(selected[-1][0]) == Path(settings["esm_python"])


def test_mini_build_is_separate_from_stock_and_reused(tmp_path, monkeypatch):
    from scripts import config, infer_cuda

    root, stock = tmp_path / "managed", tmp_path / "stock"
    stock.mkdir()
    (stock / "cf-af3").touch(mode=0o755)
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for key in (config.CUDA_DIR_ENV, config.PROTENIX_DIR_ENV):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(root))
    monkeypatch.setattr(environment, "find_cuda_backend", lambda *args: stock)
    monkeypatch.setattr(environment, "install_venv", lambda *args: Path(sys.executable))
    monkeypatch.setattr(environment, "cuda_build_compiler", lambda *args: Path("nvcc"))
    monkeypatch.setattr(environment, "doctor", lambda *args: 0)
    native = environment.protenix_dir(root)
    def help_text(command):
        return True, "protenix_mini" if command[0].parent == native else "protenix2"

    monkeypatch.setattr(environment, "probe", help_text)
    builds = []

    def build(directory, compiler):
        builds.append(directory)
        tools = native / "cpp" / "featurise"
        tools.mkdir(parents=True)
        for f in (native / "cf-af3", tools / "fetch-weights", tools / "af3-featurise"):
            f.touch(mode=0o755)
        return native

    monkeypatch.setattr(environment, "build_protenix", build)
    command = ["doctor", "create", "--skip-weights", "--model", "ptxm", "ptx", "boltz-2"]
    assert environment.main(command) == 0
    assert environment.main(command) == 0
    assert builds == [root]
    environment.apply_runtime("run")
    args = SimpleNamespace(cuda_dir=None, weights_dir=None)
    for name in ("ptx", "ptx2.0", "ptxm", "boltz-2"):
        runner = infer_cuda.resolve_backend(config.model_name(name), args, {})
        assert runner.binary == (stock if name == "boltz-2" else native) / "cf-af3"
    args.cuda_dir = stock
    assert infer_cuda.resolve_backend("protenix-v2", args, {}).binary == stock / "cf-af3"


def test_create_defaults_to_http_even_with_an_old_protenix_setting(tmp_path, monkeypatch, capsys):
    from scripts import config

    monkeypatch.delenv("STRUCTPPI_PROTENIX", raising=False)
    monkeypatch.delenv(config.MSA_USERNAME_ENV, raising=False)
    monkeypatch.delenv(config.MSA_PASSWORD_ENV, raising=False)
    monkeypatch.setenv(config.MSA_SERVER_ENV, "https://msa.example.invalid/api")
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(tmp_path))
    environment.write_runtime(tmp_path, {
        "python": sys.executable, "cuda_dir": str(tmp_path), "protenix": "/unavailable/protenix",
    })
    monkeypatch.setattr(environment, "install_venv", lambda *args: Path(sys.executable))
    monkeypatch.setattr(environment, "probe", lambda *args: (True, ""))
    monkeypatch.setattr(environment, "cuda_driver", lambda: (True, "one device"))
    monkeypatch.setattr(environment, "gpu_information", lambda: (True, "ready", []))
    monkeypatch.setattr(environment.ctypes.util, "find_library", lambda name: "libzstd.so.1")
    (tmp_path / "cf-af2").touch(mode=0o755)

    environment.apply_runtime("run")
    assert "STRUCTPPI_PROTENIX" not in environment.os.environ
    assert environment.main(["check", "--skip-weights", "--model", "af2"]) == 0
    assert "protenix" not in environment.read_runtime(tmp_path)
    output = capsys.readouterr().out
    assert "[OK] MSA HTTP client" in output
    assert "Protenix MSA" not in output


def test_build_uses_nvcc_from_cuda_home_outside_path(tmp_path, monkeypatch):
    toolkit = tmp_path / "my toolkit"
    nvcc = toolkit / "bin" / "nvcc"
    nvcc.parent.mkdir(parents=True)
    nvcc.touch(mode=0o755)
    monkeypatch.setenv("CUDA_HOME", str(toolkit))
    monkeypatch.setenv("PATH", str(tmp_path / "other-bin"))
    checkout = tmp_path / "colabfold-cuda"
    (checkout / ".git").mkdir(parents=True)
    calls = []

    def probe(command, timeout=30):
        if command[0] == nvcc:
            return True, "Cuda compilation tools, release 12.8, V12.8.93"
        if "get-url" in command:
            return True, environment.config.CUDA_REPOSITORY
        assert "rev-parse" in command
        return True, environment.config.CUDA_REVISION

    monkeypatch.setattr(environment, "probe", probe)
    monkeypatch.setattr(environment, "install_command", lambda command, **kwargs: calls.append((command, kwargs)))
    assert environment.executable("nvcc") is None
    compiler = environment.find_nvcc((12, 8))
    assert compiler == nvcc
    environment.build_cuda(checkout, compiler, ("cf-af2",))
    command, kwargs = calls[-1]
    assert command == ["bash", "build.sh", "af2", f"--cuda-home={toolkit}"]
    assert kwargs["env"]["CUDA_HOME"] == str(toolkit)
    assert kwargs["env"]["PATH"].split(os.pathsep)[0] == str(nvcc.parent)
    assert os.environ["PATH"] == str(tmp_path / "other-bin")


def test_find_nvcc_skips_an_incompatible_toolkit(tmp_path, monkeypatch):
    old = tmp_path / "old-nvcc"
    new = tmp_path / "new-nvcc"
    for path in (old, new):
        path.touch(mode=0o755)
    monkeypatch.setattr(environment, "cuda_toolkit_candidates", lambda: [old, new])
    monkeypatch.setattr(environment, "probe", lambda command, **_: (
        True, "Cuda compilation tools, release 12.6" if command[0] == old else "Cuda compilation tools, release 12.8",
    ))
    assert environment.find_nvcc((12, 8)) == new


def test_create_reports_missing_cuda_bootstrap_before_installing_python(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(environment, "find_cuda_backend", lambda *args: None)
    monkeypatch.setattr(environment, "cuda_toolkit_candidates", lambda: [tmp_path / "missing" / "nvcc"])
    monkeypatch.setattr(environment, "gpu_information", lambda: (True, "ready", [("GPU", "595", "12.0", "1", "1")]))
    monkeypatch.setattr(environment, "driver_cuda_version", lambda: (12, 8))
    monkeypatch.setattr(environment, "executable", lambda value: Path(value) if value in ("git", "bash", "g++") else None)

    def unexpected(*args):
        pytest.fail("create should identify the missing Toolkit before installing Python packages")

    monkeypatch.setattr(environment, "install_venv", unexpected)
    with pytest.raises(SystemExit) as exc:
        environment.main(["create", "--env-dir", str(tmp_path / "runtime"), "--model", "af2"])
    assert exc.value.code == 1
    stderr = capsys.readouterr().err
    assert "No executable nvcc was found" in stderr
    assert "CUDA Toolkit 12.8 or newer" in stderr
    assert "CUDA_HOME" in stderr and "--cuda-dir" in stderr
    assert "Conda is needed" in stderr


def test_create_provisions_a_compatible_toolkit_and_reuses_it(tmp_path, monkeypatch):
    root = tmp_path / "runtime"
    cuda_prefix = root / environment.config.MANAGED_CUDA_TOOLKITS_DIR / "12.6.3"
    nvcc = cuda_prefix / "bin" / "nvcc"
    run_commands = []

    def install_command(command, **kwargs):
        run_commands.append((command, kwargs))
        if command[-1] == "nvidia/label/cuda-12.6.3::cuda-toolkit==12.6.3":
            nvcc.parent.mkdir(parents=True)
            nvcc.touch(mode=0o755)
            (cuda_prefix / "conda-meta").mkdir()
            (cuda_prefix / "conda-meta/history").touch()
            (cuda_prefix / "targets/x86_64-linux/lib").mkdir(parents=True)
            (cuda_prefix / "targets/x86_64-linux/include").mkdir()

    def probe(command, **kwargs):
        if command[0] == nvcc:
            return True, "Cuda compilation tools, release 12.6, V12.6.85"
        if "get-url" in command:
            return True, environment.config.CUDA_REPOSITORY
        assert "rev-parse" in command
        return True, environment.config.CUDA_REVISION

    tools = ("git", "bash", "g++")
    real_executable = environment.executable
    monkeypatch.setattr(environment, "executable", lambda value: Path(value) if value in tools else real_executable(value))
    monkeypatch.setattr(environment, "cuda_toolkit_candidates", lambda: [])
    monkeypatch.setattr(environment, "gpu_information", lambda: (True, "ready", [("GPU", "560", "8.0", "1", "1")]))
    monkeypatch.setattr(environment, "driver_cuda_version", lambda: (12, 6))
    monkeypatch.setattr(environment, "locate_conda", lambda: Path("/opt/conda/bin/conda"))
    monkeypatch.setattr(environment, "install_command", install_command)
    monkeypatch.setattr(environment, "run_conda_install", install_command)
    monkeypatch.setattr(environment, "probe", probe)
    monkeypatch.setattr(environment, "install_venv", lambda *args: Path(sys.executable))
    monkeypatch.setattr(environment, "find_cuda_backend", lambda *args: None)
    monkeypatch.setattr(environment, "doctor", lambda args, settings: 0)

    assert environment.main(["creat", "--skip-weights", "--env-dir", str(root), "--model", "af2"]) == 0
    install = run_commands[0][0]
    assert install == [Path("/opt/conda/bin/conda"), "create", "--yes", "--prefix", cuda_prefix, "--override-channels",
                       "-c", "nvidia/label/cuda-12.6.3", "-c", "conda-forge", "nvidia/label/cuda-12.6.3::cuda-toolkit==12.6.3"]
    command, kwargs = run_commands[-1]
    library = str(cuda_prefix / "targets/x86_64-linux/lib")
    assert command == ["bash", "build.sh", "af2", f"--cuda-home={cuda_prefix}", f"--rpath={library}"]
    assert kwargs["env"]["LIBRARY_PATH"].split(os.pathsep)[0] == library
    assert kwargs["env"]["PATH"].split(os.pathsep)[0] == str(nvcc.parent)
    assert environment.read_runtime(root)["cuda_dir"] == str(root / "colabfold-cuda")

    run_commands.clear()
    assert environment.cuda_build_compiler(root) == nvcc
    assert run_commands == []


def test_create_keeps_the_previous_runtime_if_validation_fails(tmp_path, monkeypatch):
    previous = {"python": sys.executable, "cuda_dir": str(tmp_path / "existing")}
    environment.write_runtime(tmp_path, previous)
    monkeypatch.setattr(environment, "find_cuda_backend", lambda *args: tmp_path / "new")
    monkeypatch.setattr(environment, "install_venv", lambda *args: Path(sys.executable))
    monkeypatch.setattr(environment, "doctor", lambda args, settings: 1)
    assert environment.main(["create", "--env-dir", str(tmp_path), "--model", "af2"]) == 1
    assert environment.read_runtime(tmp_path) == previous


def test_create_can_prepare_the_python_interpreter_for_esmfold2(tmp_path, monkeypatch):
    operations = []
    prefix = tmp_path / "esmfold2-python"
    python = prefix / "bin/python"
    monkeypatch.setattr(environment, "executable", lambda value: None)
    monkeypatch.setattr(environment, "conda_executable", lambda *args: None)
    monkeypatch.setattr(environment, "install_conda_prefix", lambda *args: operations.append(args))

    def install_venv(root, interpreter, packages, import_code):
        assert root == tmp_path / "esmfold2"
        assert interpreter == python
        assert environment.config.ESMFOLD2_REQUIREMENT in packages
        return root / "bin/python"

    monkeypatch.setattr(environment, "install_venv", install_venv)
    assert environment.choose_esm(None, {}, tmp_path) == tmp_path / "esmfold2/bin/python"
    assert operations == [(prefix, ("conda-forge",), "python=3.12")]


def test_conda_install_retains_http_errors_from_stderr(capsys):
    command = [sys.executable, "-c", 'import sys; sys.stderr.write("CondaHTTPError: HTTP 503\\n"); sys.exit(1)']
    with pytest.raises(subprocess.CalledProcessError) as error:
        environment.run_conda_install(command)
    assert error.value.output == "CondaHTTPError: HTTP 503\n"
    assert "CondaHTTPError: HTTP 503" in capsys.readouterr().out


def test_cuda_toolkit_retries_http_503_on_nvidia_main_without_changing_version(tmp_path, monkeypatch):
    commands = []

    def install(prefix, channels, package):
        commands.append((prefix, channels, package))
        if len(commands) == 1:
            raise subprocess.CalledProcessError(1, "conda", output="CondaHTTPError: HTTP 503 SERVICE UNAVAILABLE")

    monkeypatch.setattr(environment, "install_conda_prefix", install)
    environment.install_cuda_release(tmp_path, "12.8.1")
    assert commands == [
        (tmp_path, ("nvidia/label/cuda-12.8.1", "conda-forge"), "nvidia/label/cuda-12.8.1::cuda-toolkit==12.8.1"),
        (tmp_path, ("nvidia", "conda-forge"), "nvidia::cuda-toolkit==12.8.1"),
    ]


@pytest.mark.parametrize("output", ["CondaHTTPError: HTTP 403", "PackagesNotFoundError"])
def test_cuda_toolkit_preserves_permanent_conda_errors(tmp_path, monkeypatch, output):
    attempts = []
    failure = subprocess.CalledProcessError(1, "conda", output=output)

    def install(*args):
        attempts.append(args)
        raise failure

    monkeypatch.setattr(environment, "install_conda_prefix", install)
    with pytest.raises(subprocess.CalledProcessError) as reported:
        environment.install_cuda_release(tmp_path, "12.8.1")
    assert reported.value is failure
    assert len(attempts) == 1


def test_doctor_uses_model_default_cache_without_overrides(tmp_path, monkeypatch):
    saved = {}
    monkeypatch.delenv("SIMPLEFOLD2_PYTHON", raising=False)
    monkeypatch.setattr(environment, "active_runtime", lambda root: {})
    monkeypatch.setattr(environment, "cuda_driver", lambda: (True, "ready"))
    monkeypatch.setattr(environment, "gpu_information", lambda: (True, "ok", []))
    monkeypatch.setattr(environment, "probe", lambda cmd: (True, ""))
    monkeypatch.setattr(environment.managed_tools, "ensure", lambda root, tool: Path(sys.executable))
    monkeypatch.setattr(environment.managed_tools, "installed", lambda root, tool: Path(sys.executable))

    def capture(command, env):
        saved.update(command=command, env=env)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(environment.subprocess, "run", capture)
    # Stop just before actual inference. The child must find the same managed
    # environment and reuse both the Apple and Hugging Face caches.
    args = ["doctor", "--model", "sf2", "--sf-version", "155m", "--env-dir", str(tmp_path),
            "--result-dir", str(tmp_path/"results")]
    with pytest.raises(SystemExit):
        environment.main(args)
    assert saved["env"]["STRUCTPPI_ENV_DIR"] == str(tmp_path)
    assert "simplefold2_155m" in saved["command"]
    assert not {"--cache-dir", "--weights-dir", "--simplefold2-python"}.intersection(saved["command"])
    with pytest.raises(SystemExit):
        environment.main([*args, "--weights-dir", str(tmp_path/"weights")])
    assert saved["command"][saved["command"].index("--weights-dir")+1] == tmp_path/"weights"
