"""The install location must also be the default in a fresh inference process."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from scripts import config, environment, infer_cuda, models, prediction_io, weights


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(tmp_path / "env"))
    for key in (config.WEIGHTS_ENV, config.CUDA_DIR_ENV, "SIMPLEFOLD2_CACHE", "HF_HUB_CACHE",
                "SIMPLEFOLD2_ESMC", "SIMPLEFOLD2_E1", "SIMPLEFOLD2_PYTHON", "ESMFOLD2_MODEL"):
        monkeypatch.delenv(key, raising=False)
    return tmp_path


def fake_backend(home, monkeypatch, *, fail=False):
    binary = home / "bin"
    binary.mkdir()
    fetch = binary / "cf-fetch"
    bundles = {spec.checkpoint: spec.weight_files for spec in config.MODELS.values() if spec.binary == "cf-af2"}
    fetch.write_text(f"""#!{sys.executable}
import sys
from pathlib import Path
assert sys.argv[1].startswith('--weights-dir=')
root = Path(sys.argv[1].split('=',1)[1])
for name in {bundles!r}[sys.argv[2]]:
    path = root / name
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        path.write_text('installed')
if {fail!r}:
    sys.exit(3)
""")
    fetch.chmod(0o755)
    (binary / "cf-af2").touch(mode=0o755)
    monkeypatch.setattr(environment, "pip_backend", lambda: binary)
    return binary


def test_default_paths_cli_and_saved_override(home, monkeypatch):
    binary = fake_backend(home, monkeypatch)
    assert config.weights_dir() == home / "weights/structppi"
    custom = home / "custom weights"
    legacy = home / ".cache/localfold/model-multimer"
    legacy.mkdir(parents=True)
    for name in config.MODELS["af2m"].weight_files:
        (legacy / Path(name).name).write_bytes(b"old")
    assert models.main(["install", "--model", "af2", "af2m", "--weights-dir", str(custom)]) == 0
    assert config.weights_dir() == custom
    assert config.sf2_cache(SimpleNamespace()) == custom
    assert (custom / "model-multimer/weights-00.int5.bin").read_bytes() == b"old"
    assert (custom / "model/weights-00.int5.bin").read_bytes() == b"installed"
    assert (custom / "model/weights-08.f32.bin").read_bytes() == b"installed"
    assert set(config.MODELS["af2"].weight_files).isdisjoint(config.MODELS["af2m"].weight_files)
    args = SimpleNamespace(weights_dir=None, cuda_dir=binary)
    assert infer_cuda.resolve_backend("af2", args, {}).weights == custom
    monkeypatch.setenv(config.WEIGHTS_ENV, str(home / "environment"))
    assert config.weights_dir() == home / "environment"
    assert config.sf2_cache(args) == home / "environment"
    args.weights_dir = home / "explicit"
    assert infer_cuda.resolve_backend("af2", args, {}).weights == args.weights_dir
    assert config.sf2_cache(args) == args.weights_dir
    assert not (home / "explicit").exists()


def test_failed_install_preserves_current_root(home, monkeypatch):
    fake_backend(home, monkeypatch, fail=True)
    weights.remember(home / "old", environment.environment_dir())
    with pytest.raises(SystemExit) as exc:
        models.main(["install", "--model", "af2", "--weights-dir", str(home / "new")])
    assert exc.value.code == 1
    assert config.weights_dir() == home / "old"


def test_create_installs_before_publishing_runtime(home, monkeypatch):
    binary = fake_backend(home, monkeypatch)
    monkeypatch.setattr(environment, "install_venv", lambda *args: Path(sys.executable))
    monkeypatch.setattr(environment, "find_cuda_backend", lambda *args: binary)
    monkeypatch.setattr(environment, "doctor", lambda *args: 0)
    root = home / "selected"
    assert environment.main(["doctor", "create", "--model", "af2", "--weights-dir", str(root)]) == 0
    assert all((root / f).exists() for f in config.MODELS["af2"].weight_files)
    assert config.weights_dir() == root
    assert environment.read_runtime(environment.environment_dir())["models"] == ["af2"]


def test_installer_pins_both_language_models_and_uses_shared_cache(home, monkeypatch):
    root = home / "cache"
    calls = []
    monkeypatch.setattr(environment, "simplefold2_python", lambda *args, **kwargs: sys.executable)
    monkeypatch.setattr(weights.subprocess, "run", lambda cmd, **kwargs: calls.append((cmd,kwargs)))
    monkeypatch.setattr(weights, "hub_install", lambda py, cache, repo, revision: calls.append((cache,repo,revision)))
    args = SimpleNamespace(env_dir=None, weights_dir=root, backend="cuda", sf_model="simplefold2_155m")
    weights.install(args, {}, ("simplefold2",))
    assert calls[0][0][-2:] == [str(root), "simplefold2_155m"]
    assert calls[0][1]["env"]["HF_HUB_CACHE"] == str(root)
    assert calls[1:] == [(root, *pair) for pair in config.SF2_LANGUAGE_MODELS.values()]
    assert "HF_HUB_CACHE" not in os.environ


def test_partial_snapshot_and_weight_identity(home):
    root = config.weights_dir()
    repo, rev = config.SF2_LANGUAGE_MODELS["SIMPLEFOLD2_ESMC"]
    folder = config.hub_snapshot(root, repo, rev)
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    index = {"weight_map":{"a":"a.safetensors","b":"b.safetensors"}}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))
    (folder / "a.safetensors").write_bytes(b"A")
    assert not config.snapshot_ready(folder)
    (folder / "b.safetensors").write_bytes(b"B")
    assert config.snapshot_ready(folder)
    assert len(prediction_io.weight_identity("simplefold2", root)) == 2
    refs = folder.parent.parent / "refs"
    refs.mkdir()
    (refs / "main").write_text(rev)
    backend = dict(name="esm-python", model="biohub/ESMFold2", esmc=None, ccd=None)
    found = prediction_io.weight_identity("esmfold2", root, backend=backend)
    assert str(folder / "a.safetensors") in found


def test_mini_installer_checks_bytes_and_invalidates_stale_raw(home, monkeypatch):
    import hashlib

    spec = config.MODELS["protenix-mini"]
    target = home / spec.weight_files[0]
    raw = target.with_name(target.name + ".raw")
    raw.mkdir(parents=True)
    (raw / "done").touch()
    target.write_bytes(b"old")
    source = target.parent / ".source"
    source.write_text("unrelated")
    monkeypatch.setattr(config, "PROTENIX_MINI_SHA256", hashlib.sha256(b"verified").hexdigest())
    downloads = [b"truncated", b"verified"]

    def download(cmd, check):
        assert check and cmd[-1].startswith("https://huggingface.co/sokrypton/af3-any-model/resolve/")
        Path(cmd[-2]).write_bytes(downloads.pop(0))

    monkeypatch.setattr(weights.subprocess, "run", download)
    with pytest.raises(RuntimeError, match="SHA-256"):
        weights.native_install("protenix-mini", home, None)
    assert (raw / "done").exists() and target.read_bytes() == b"old" and source.read_text() == "unrelated"
    weights.native_install("protenix-mini", home, None)
    weights.native_install("protenix-mini", home, None)
    assert target.read_bytes() == b"verified" and not raw.exists()
    assert source.read_text() == spec.source.replace("/tree/", "/resolve/") + "/" + target.name
    assert not downloads


def test_python_backend_uses_installed_model_shared_language_model_and_ccd(home):
    root = config.weights_dir()
    repo = "biohub/ESMFold2-Fast"
    expected = []
    for name, revision in [(repo, "a" * 40), config.SF2_LANGUAGE_MODELS["SIMPLEFOLD2_ESMC"],
                           ("biohub/ESMFold2", "b" * 40)]:
        path = config.hub_snapshot(root, name, revision)
        path.mkdir(parents=True)
        expected.append(str(path))
        if name == "biohub/ESMFold2":
            (path / "ccd.pkl").write_bytes(b"dictionary")
        else:
            (path / "config.json").write_text("{}")
            (path / "model.safetensors").write_bytes(b"test")
        if name != "biohub/ESMC-6B":
            refs = path.parent.parent / "refs"
            refs.mkdir()
            (refs / "main").write_text(revision)

    assert config.esm_sources(root, repo) == tuple(expected)
    assert config.esm_sources(root, repo, "custom-esmc", "custom-ccd") == (expected[0], "custom-esmc", "custom-ccd")
    weights.hub_install("missing-python", root, repo)
    weights.hub_install("missing-python", root, "biohub/ESMFold2", ccd=True)
    weights.hub_install("missing-python", root, *config.SF2_LANGUAGE_MODELS["SIMPLEFOLD2_ESMC"])


def test_quick_check_reports_missing_apple_shards_and_language_models(home):
    root = config.weights_dir()
    model = "simplefold2_155m"
    path = root / model
    path.mkdir(parents=True)
    (path / "config.yaml").write_text("name: test")
    (path / "export_metadata.json").write_text(json.dumps({"files":{"model.safetensors":{"bytes":4}}}))
    (path / "model.safetensors").write_bytes(b"tiny")
    missing = list(environment.missing_sf2_weights(root, model))
    assert missing == ["simplefold2_confidence", "biohub/ESMC-6B", "Profluent-Bio/E1-600m"]
    (path / "model.safetensors").write_bytes(b"")
    assert model in environment.missing_sf2_weights(root, model)


def test_pinned_hub_download_is_used_without_a_main_ref(home, monkeypatch):
    root = config.weights_dir()
    calls = []

    def snapshot(cmd, **kwargs):
        options = json.loads(cmd[-1])
        repo = options["repo_id"]
        revision = options["revision"]
        calls.append((repo, revision))
        assert options["cache_dir"] == kwargs["env"]["HF_HUB_CACHE"] == str(root)
        folder = config.hub_snapshot(root, repo, revision)
        folder.mkdir(parents=True, exist_ok=True)
        if options["allow_patterns"] == ["ccd.pkl"]:
            (folder / "ccd.pkl").write_bytes(b"dict")
        else:
            (folder / "config.json").write_text("{}")
            (folder / "model.safetensors").write_bytes(b"model")

    monkeypatch.setattr(weights.subprocess, "run", snapshot)
    args = SimpleNamespace(backend="python", env_dir=None, weights_dir=None)
    weights.install(args, {"python":sys.executable}, ("esmfold2-fast",))
    weights.install(args, {"python":sys.executable}, ("esmfold2-fast",))
    assert len(calls) == 3
    sources = config.esm_sources(root, "biohub/ESMFold2-Fast")
    for path, (repo, revision) in zip(sources, calls, strict=True):
        assert Path(path) == config.hub_snapshot(root, repo, revision)
        assert not (Path(path).parent.parent / "refs").exists()
