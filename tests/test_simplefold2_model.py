"""Exercise the same model lifecycle across CLI entry points using local predictors."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import config, environment
from scripts.run_report import predictions
from test_bench_pairs import apple_backend
from test_infer_cuda import FAKE_CUDA, make_inputs, make_runner, read_table, run_cli
from test_pair_batch import setup_batch


def test_registry_aliases_and_dry_run(tmp_path):
    jobs = list(predictions(["simplefoldv2", "sf2", "simplefold-v2", "simplefold2", "af2"], None))
    assert jobs == [("simplefold2", "simplefold2", 42), ("af2", "af2", 0)]
    assert [j.model for j in predictions(["all"], None)] == list(config.MODELS)
    assert {"protenix-v2", "protenix-mini"} <= config.MODELS.keys()
    make_inputs(tmp_path)
    preview = run_cli(tmp_path, "run", "-q", "query.fa", "-t", "target.fa", "--dry-run",
                      "--model", "all", "--seed", "10", "11", "--simplefold2-python", "missing")
    count = len(config.MODELS)
    assert preview.returncode == 0 and f"{count} model(s)" in preview.stdout and f"{2 * count} predictions" in preview.stdout


def test_apple_output_format_without_weights(tmp_path):
    """Exercise the real Apple file writers with synthetic coordinates and confidence values."""
    import numpy as np

    apple = pytest.importorskip("simplefold2.predict")
    from simplefold2.data.query import Chain, Query
    from scripts.prediction_io import validate_prediction
    from scripts.simplefold2_runner import normalize_output

    sequences = tuple(config.DOCTOR_SAMPLE_CHAINS.values())
    chains = [Chain(molecule_type="protein", chain_ids=[label], sequence=seq)
              for label, seq in zip("AB", sequences, strict=True)]
    atoms = apple.build_structure(Query("example", chains))["atom_array"]
    ca = atoms[atoms.atom_name == "CA"]
    prefix = tmp_path / "example/seed_42/example_seed_42"
    prefix.parent.mkdir(parents=True)
    apple.write_structure(atoms, atoms.coord, f"{prefix}_sample_0.cif", entry_id=prefix.name,
                          b_factors=np.full(len(atoms), 90.0))
    summary = dict(iptm=0.8, ptm=0.7, avg_plddt=90., chain_pair_iptm={"A": {"B": 0.8}, "B": {"A": 0.7}})
    matrix = np.zeros((len(ca), len(ca)))
    apple.Predictor._write_confidence(SimpleNamespace(write_pae=True), prefix, dict(
        summary=summary, pae=matrix, pde=matrix, token_chain_ids=ca.chain_id, token_res_ids=ca.res_id))
    result = tmp_path / "normalized"
    normalize_output(tmp_path, "example", 42, result)
    validate_prediction(result, sequences)
    converted = json.loads((result / config.CONFIDENCE_SUMMARY_FILENAME).read_text())
    assert converted["mean_plddt"] == 90
    assert converted["chain_pair_iptm"] == [[None, 0.8], [0.7, None]]


def test_infer_then_score_and_forwarding(tmp_path):
    import pandas as pd

    make_inputs(tmp_path)
    apple_backend(tmp_path)
    checkpoint = tmp_path / "custom"
    checkpoint.mkdir()
    weights = checkpoint / "model.safetensors"
    weights.write_bytes(b"initial")
    args = ["-q", "query.fa", "-t", "target.fa", "--model", "sf2", "--no-msa",
            "--simplefold2-python", str(tmp_path / "apple"), "--sampler", "reference", "--offload-plm",
            "--sf-model", "custom", "--cache-dir", "my cache", "--result-dir", "out"]
    infer = run_cli(tmp_path, "infer", *args)
    assert infer.returncode == 0, infer.stderr
    root = tmp_path / "out"
    case = root / "infer/simplefold2"
    manifest = json.loads((case / "prediction.json").read_text())
    assert manifest["checkpoint"] == "custom" and manifest["alignments"] == []
    assert "Inference parameters for simplefold2 (custom)" in (root / "infer.log").read_text()
    assert manifest["weights"]
    assert manifest["parameters"] == {"seed": 42}
    assert manifest["backend"]["sampler"] == "reference" and manifest["backend"]["offload_plm"]
    assert set(manifest["artifacts"]) == {"fold.cif", "fold_confidences.json", "fold_summary_confidences.json"}
    assert not (root / "msa").exists() and not (root / "screen.tsv").exists()
    score = run_cli(tmp_path, "score", "--result-dir", "out")
    assert score.returncode == 0, score.stderr
    first = pd.read_csv(root / "score/scores.csv")
    repeated = run_cli(tmp_path, "run", *args)
    assert repeated.returncode == 0, repeated.stdout + repeated.stderr
    pd.testing.assert_frame_equal(pd.read_csv(root / "score/scores.csv"), first, check_dtype=False)
    row, = read_table(root / "tasks.tsv")
    assert row["model"] == "simplefold2" and row["inference"] == "reused" and row["status"] == "ok"
    assert float(read_table(root / "summary.tsv")[0]["simplefold2.ipsae"]) > 0
    assert len((tmp_path / "requests").read_text().splitlines()) == 1
    weights.write_bytes(b"replacement")
    assert run_cli(tmp_path, "run", *args).returncode == 0
    assert read_table(root / "tasks.tsv")[0]["inference"] == "computed"
    assert len((tmp_path / "requests").read_text().splitlines()) == 2
    changed = run_cli(tmp_path, "run", *args, "--sampler", "cuda-graph")
    assert changed.returncode == 1 and (case / "prediction.json").is_file()
    assert read_table(root / "tasks.tsv")[0]["status"] == "failed"


def test_batched_mixed_workflow_uses_one_shared_queue(tmp_path):
    args = setup_batch(tmp_path)
    apple_backend(tmp_path)
    run = run_cli(tmp_path, "run", *args, "--model", "SimpleFoldV2", "--model", "boltz-2",
                  "--model", "sf2", "--simplefold2-python", str(tmp_path / "apple"), "--no-msa", "--seed", "4", "5")
    assert run.returncode == 0, run.stdout + run.stderr
    root = tmp_path / "out"
    assert not (root / "msa").exists()
    rows = read_table(root / "pair_tasks.tsv")
    assert len(rows) == 8 and all(r["status"] == "ok" for r in rows)
    assert [r["model"] for r in rows[:4]] == ["simplefold2", "simplefold2", "boltz-2", "boltz-2"]
    assert (tmp_path / "requests").read_text().splitlines() == ["4,5 pair_000000001 pair_000000003"]
    assert all((root / r["structure"]).is_file() for r in rows)


@pytest.mark.parametrize("model,checkpoint", [("af2", "model_1_ptm"), ("af2m", "model_1_multimer_v3")])
def test_af2_ranks_and_simplefold2_refines(tmp_path, model, checkpoint):
    make_inputs(tmp_path)
    make_runner(tmp_path / "cf-af2", FAKE_CUDA)
    apple_backend(tmp_path)
    args = ["screen", "-q", "query.fa", "-t", "target.fa", "-o", "out", "--model", model, "--top-k", "1",
            "--cuda-dir", ".", "--refine-model", "sf2", "--refine-seed", "4", "5", "--no-msa",
            "--simplefold2-python", str(tmp_path / "apple")]
    root = tmp_path / "out"
    for inference in ("computed", "reused"):
        run = run_cli(tmp_path, *args)
        assert run.returncode == 0, run.stdout + run.stderr
        row, = read_table(root / "screen.tsv")
        assert (row["model"], row["checkpoint"]) == (model, checkpoint)
        assert (row["seed"], row["selected"], row["inference"]) == ("0", "1", inference)
        tasks = read_table(root / "pair_tasks.tsv")
        assert [(r["model"], r["seed"]) for r in tasks] == [("simplefold2", "4"), ("simplefold2", "5")]
        assert all(r["status"] == "ok" and r["inference"] == inference for r in tasks)
    assert len((tmp_path / "requests").read_text().splitlines()) == 1


def test_simplefold2_can_be_the_direct_baseline_and_refiner(tmp_path):
    args = setup_batch(tmp_path)[:-2]
    apple_backend(tmp_path)
    options = [*args, "--no-msa", "--simplefold2-python", str(tmp_path / "apple")]
    direct = run_cli(tmp_path, "run", *options, "-o", "direct", "--model", "simplefold2")
    assert direct.returncode == 0, direct.stdout + direct.stderr
    screen = run_cli(tmp_path, "screen", *options, "-o", "ranking", "--model", "boltz-2",
                     "--top-k", "1", "--refine-model", "simplefoldv2")
    assert screen.returncode == 0, screen.stdout + screen.stderr
    comparison = run_cli(tmp_path, "evaluate-screen", "-i", "ranking", "--baseline", "direct")
    assert comparison.returncode == 0, comparison.stdout + comparison.stderr
    metrics = json.loads(comparison.stdout)
    assert metrics["screen"]["refine_models"] == ["simplefold2"]
    assert metrics["top_k_overlap"] == metrics["af_top_k_overlap"] == {"simplefold2": 1}
    assert metrics["wall_speedup"] > 0


def test_simplefold2_failure_is_local_to_model(tmp_path):
    make_inputs(tmp_path)
    make_runner(tmp_path / "cf-af2", FAKE_CUDA)
    run = run_cli(tmp_path, "run", "-q", "query.fa", "-t", "target.fa", "-o", "out", "--no-msa",
                  "--model", "simplefold2", "--model", "af2", "--simplefold2-python", "missing", "--cuda-dir", ".")
    assert run.returncode == 1
    failed, ok = read_table(tmp_path / "out/tasks.tsv")
    assert failed["status"] == "failed" and "SimpleFold2 Python" in failed["reason"]
    assert ok["status"] == "ok" and ok["ipsae"]


def test_simplefold2_managed_environment_without_native_binaries(tmp_path, monkeypatch):
    root = tmp_path / "runtime"
    probes = []
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(root))
    monkeypatch.delenv("SIMPLEFOLD2_PYTHON", raising=False)
    monkeypatch.setattr(environment, "pip_backend", lambda: None)
    monkeypatch.setattr(environment, "install_venv", lambda *args: Path(sys.executable))
    monkeypatch.setattr(environment, "probe", lambda command: (probes.append(command) is None, ""))
    monkeypatch.setattr(environment, "cuda_driver", lambda: (True, "ready"))
    monkeypatch.setattr(environment, "gpu_information", lambda: (True, "ready", []))

    def unexpected(*args):
        raise AssertionError("SimpleFold2 should not need the LocalFold executables or a compiler")

    monkeypatch.setattr(environment, "find_cuda_backend", unexpected)
    monkeypatch.setattr(environment, "cuda_build_compiler", unexpected)
    assert environment.main(["create", "--skip-weights", "--model", "simplefoldv2", "--simplefold2-python", sys.executable]) == 0
    settings = environment.read_runtime(root)
    assert "cuda_dir" not in settings and settings["models"] == ["simplefold2"]
    assert environment.main(["doctor", "--quick"]) == 0
    assert sum("simplefold2" in str(cmd) for cmd in probes) == 2
    environment.apply_runtime("infer")
    assert environment.os.environ["SIMPLEFOLD2_PYTHON"] == sys.executable
