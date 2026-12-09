import argparse
import sys
from pathlib import Path

from scripts import environment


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
        env_dir=env_dir, cuda_dir=str(cuda), protenix=sys.executable,
        esm_python=sys.executable, weights_dir=tmp_path / "weights",
    )
    assert environment.doctor(options) == 1
    assert (str(cuda / "cf-af2"), "--help") in calls
    captured = capsys.readouterr()
    assert "[FAIL] cf-ef2" in captured.out
    assert "7000/32000 MiB free" in captured.out
    assert not env_dir.exists()


def test_saved_runtime_keeps_explicit_backend_override(tmp_path, monkeypatch):
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(tmp_path))
    monkeypatch.delenv("STRUCTPPI_PROTENIX", raising=False)
    monkeypatch.setenv("COLABFOLD_CUDA_DIR", "/user/cuda")
    settings = dict(
        python=str(tmp_path / "venv/bin/python"), esm_python=str(tmp_path / "esmfold2/bin/python"),
        protenix=str(tmp_path / "protenix/bin/protenix"), cuda_dir=str(tmp_path / "cuda"),
    )
    environment.write_runtime(tmp_path, settings)
    selected = []
    monkeypatch.setattr(environment.os, "execv", lambda path, args: selected.append((path, args)))
    monkeypatch.setattr(sys, "argv", ["main.py", "run", "--help"])

    environment.apply_runtime("run")
    assert selected[0][0] == settings["python"]
    assert selected[0][1][-2:] == ["run", "--help"]
    assert environment.os.environ["STRUCTPPI_PROTENIX"] == settings["protenix"]
    assert environment.os.environ["COLABFOLD_CUDA_DIR"] == "/user/cuda"
    environment.apply_runtime("esmfold2-fold")
    assert Path(selected[-1][0]) == Path(settings["esm_python"])
