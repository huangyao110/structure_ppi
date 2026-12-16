"""Check optional crop setup without hitting download servers or requiring a GPU."""

import hashlib
import io
import shutil
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from scripts import crop_tools, environment
from test_infer_cuda import setup_disopred


def archive(path, files):
    with tarfile.open(path, "w:gz") as package:
        for name in files:
            data = b"fixture\n"
            entry = tarfile.TarInfo(f"package/{name}")
            entry.size = len(data)
            package.addfile(entry, io.BytesIO(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def packages(tmp_path, monkeypatch):
    monkeypatch.delenv("DISOPRED_HOME", raising=False)
    monkeypatch.delenv("DSO_LIB_PATH", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setattr(crop_tools.platform, "machine", lambda: "x86_64")
    programs = [f"bin/{name}" for name in crop_tools.BINARIES]
    data = [f"data/{name}" for name in crop_tools.DATA_FILES]
    disopred = archive(tmp_path / "disopred", programs + data + ["LICENSE"])
    lib = archive(tmp_path / "library", ["fixture.dso"])
    blast = archive(tmp_path / "blast", ["bin/psiblast", "bin/blastn", "LICENSE"])
    monkeypatch.setattr(crop_tools, "DISOPRED", ("disopred", disopred))
    monkeypatch.setattr(crop_tools, "LIBRARY", ("library", lib))
    monkeypatch.setattr(crop_tools, "BLAST", {"x86_64": ("x64", blast)})
    downloads = []

    def download(url, dest):
        name = "blast" if url.startswith("https://ftp.ncbi.nlm.nih.gov/") else url
        downloads.append(name)
        shutil.copyfile(tmp_path / name, dest)

    monkeypatch.setattr(crop_tools, "_download", download)
    return downloads


def test_read_only_discovery_and_concurrent_preparation(tmp_path, packages):
    root = tmp_path / "runtime"
    with pytest.raises(crop_tools.NotPrepared, match="DISOPRED3, dso_lib, PSI-BLAST"):
        crop_tools.resolve(root)
    assert not root.exists() and not packages
    with ThreadPoolExecutor(max_workers=3) as pool:
        tools = list(pool.map(lambda _: crop_tools.resolve(root, prepare=True), range(3)))
    assert all(item == crop_tools.resolve(root) for item in tools)
    assert len(tools[0].validate()) == 64
    assert not (tools[0].psiblast.parent / "blastn").exists()
    assert sorted(packages) == ["blast", "disopred", "library"]


def test_checksum_failure_does_not_publish_partial_download(tmp_path, packages):
    root = tmp_path / "runtime"
    library = tmp_path / "library"
    original = library.read_bytes()
    library.write_bytes(b"interrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch for dso_lib"):
        crop_tools.resolve(root, prepare=True)
    with pytest.raises(crop_tools.NotPrepared, match="dso_lib"):
        crop_tools.resolve(root)
    library.write_bytes(original)
    crop_tools.resolve(root, prepare=True).validate()
    assert packages == ["disopred", "library", "library", "blast"]


def test_archive_rejects_parent_paths(tmp_path):
    package = tmp_path / "package"
    archive(package, ["../outside"])
    with pytest.raises(ValueError, match="Unsafe entry"):
        crop_tools._unpack(package, tmp_path / "unpack", "test")
    assert not (tmp_path / "outside").exists()


def test_explicit_paths_win_and_are_never_modified(tmp_path, monkeypatch, packages):
    home = setup_disopred(tmp_path, monkeypatch)
    library = tmp_path / "shared"
    (home / "dso_lib").rename(library)
    monkeypatch.setenv("DSO_LIB_PATH", str(library))
    root = tmp_path / "runtime"
    tools = crop_tools.resolve(root, prepare=True)
    assert tools.home == home and tools.library == library
    tools.validate()
    (library / "fixture.dso").unlink()
    with pytest.raises(FileNotFoundError, match="fixture.dso"):
        tools.validate()
    monkeypatch.setenv("DISOPRED_HOME", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="DISOPRED_HOME"):
        crop_tools.resolve(root, prepare=True)
    assert not packages and not root.exists()


def test_doctor_checks_crop_in_both_modes_and_create_can_install(tmp_path, monkeypatch, packages, capsys):
    root = tmp_path / "runtime"
    cuda = tmp_path / "cuda"
    cuda.mkdir()
    (cuda / "cf-af2").touch(mode=0o755)
    monkeypatch.setattr(environment, "probe", lambda *args: (True, ""))
    monkeypatch.setattr(environment, "cuda_driver", lambda: (True, "ready"))
    monkeypatch.setattr(environment, "gpu_information", lambda: (True, "ready", []))
    monkeypatch.setattr(environment, "install_venv", lambda *args: Path(sys.executable))
    monkeypatch.setattr(environment.ctypes.util, "find_library", lambda name: "libzstd.so.1")
    for program in ("curl", "gzip"):
        (cuda / program).touch(mode=0o755)
    monkeypatch.setenv("PATH", str(cuda))
    samples = []
    monkeypatch.setattr(environment, "run_doctor_sample", lambda *args: samples.append(args))
    options = ["--model", "af2", "--env-dir", str(root), "--cuda-dir", str(cuda)]
    for flags in (["--quick"], []):
        assert environment.main(["doctor", *options, *flags]) == 0
        assert "[INFO] Crop (--crop): DISOPRED3, dso_lib, PSI-BLAST" in capsys.readouterr().out
    assert len(samples) == 1 and not packages and not root.exists()
    assert environment.main(["doctor", "create", "--skip-weights", *options, "--with-crop"]) == 0
    assert "[OK] Crop (--crop)" in capsys.readouterr().out
    assert environment.main(["doctor", *options, "--quick"]) == 0
    assert "[OK] Crop (--crop)" in capsys.readouterr().out
    assert len(samples) == 1 and len(packages) == 3

    monkeypatch.setenv("DISOPRED_HOME", str(tmp_path / "invalid"))
    assert environment.main(["doctor", *options, "--quick"]) == 0
    assert "[WARN] Optional crop" in capsys.readouterr().out
    assert environment.main(["doctor", "create", "--skip-weights", *options, "--with-crop"]) == 1
    assert "[FAIL] Crop (--crop)" in capsys.readouterr().out


def test_invalid_alignment_stops_before_install(tmp_path, packages, monkeypatch):
    from scripts.trim_disorder import trim_pair

    root = tmp_path / "runtime"
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(root))
    chain = "A" * 15
    path = tmp_path / "empty.a3m"
    path.write_text(f">query\n{chain}\n")
    with pytest.raises(ValueError, match="homologous row"):
        trim_pair((chain, chain), [path, path], tmp_path / "out")
    assert not root.exists() and not packages
