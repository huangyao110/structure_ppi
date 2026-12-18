"""Regression checks for score invariance, corrupt predictions and run isolation."""

import json

import pytest

from scripts.calc_ipsae import calc_ipsae
from test_infer_cuda import FAKE_CUDA, make_runner, read_table, run_cli
from test_inference_performance import pair_args


def test_directional_reduction_and_invalid_pae(tmp_path):
    root = tmp_path / "infer"
    template = FAKE_CUDA.split('out.write_text("""')[1].split('ATOM 1')[0]
    for name, ids, pae in [
        ("AB", "AB", [[0, 1], [9, 0]]), ("BA", "BA", [[0, 9], [1, 0]]),
        ("oversize", "AB", [[0, 1, 2], [9, 0, 3], [4, 5, 0]]),
        ("missing", "AB", [[0, float("nan")], [float("nan"), 0]]),
        ("misaligned", "AB", [[0, 1], [9, 0]]),
    ]:
        path = root / name
        path.mkdir(parents=True)
        atoms = [f"ATOM {i} CA GLY {c} 1 {3.8 if c == 'B' else 0} 0 0" for i, c in enumerate(ids, 1)]
        (path / "fold.cif").write_text(template + "\n".join(atoms) + "\n#\n")
        (path / "fold_confidences.json").write_text(json.dumps(dict(
            pae=pae, atom_plddts=[90, 90], token_chain_ids=list(ids),
            token_res_ids=[1, 2 if name == "misaligned" else 1])))
        (path / "fold_summary_confidences.json").write_text('{"iptm":0.3}')
    scores = calc_ipsae(root, tmp_path / "scores.csv")
    assert scores.loc["AB", "ipsae"] == scores.loc["BA", "ipsae"] == 0.5
    assert scores.loc["AB", "ccc"] == scores.loc["BA", "ccc"] == 1
    for name in ("oversize", "missing", "misaligned"):
        assert scores.loc[name, ["ipsae", "ccc"]].isna().all()
        assert scores.loc[name, "ipsae_error"]


@pytest.mark.parametrize("change", [
    'data["pae"] = [[0,1,2],[9,0,3],[4,5,0]]',
    'data["pae"][0][1] = float("nan")',
    'data["token_chain_ids"] = ["B", "A"]',
    'data["atom_plddts"] = [90]',
    'out.write_text(out.read_text().replace("GLY A", "VAL A"))',
])
def test_success_exit_does_not_publish_invalid_prediction(tmp_path, change):
    args = (*pair_args(tmp_path), "--model", "boltz-2")
    make_runner(tmp_path / "cf-af3", FAKE_CUDA + '''
conf = out.with_name(out.stem + "_confidences.json")
data = json.loads(conf.read_text())
''' + change + '\nconf.write_text(json.dumps(data))\n')
    result = run_cli(tmp_path, *args)
    assert result.returncode == 1
    assert not (tmp_path / "out/infer/boltz-2").exists()
    assert read_table(tmp_path / "out/tasks.tsv")[0]["status"] == "failed"


def test_corruption_retry_and_historical_score_isolation(tmp_path):
    args = (*pair_args(tmp_path), "--model", "boltz-2")
    make_runner(tmp_path / "cf-af3", FAKE_CUDA)
    assert run_cli(tmp_path, *args).returncode == 0
    root = tmp_path / "out"
    damaged = root / "infer/boltz-2/fold_confidences.json"
    damaged.write_text("{")
    other = run_cli(tmp_path, *args, "--seed", "1")
    assert other.returncode == 0, other.stdout + other.stderr
    assert read_table(root / "summary.tsv")[0]["completed"] == "1"
    assert "boltz-2," in (root / "score/scores.csv").read_text()
    assert run_cli(tmp_path, "score", "--result-dir", str(root)).returncode == 1
    repaired = run_cli(tmp_path, *args)
    assert repaired.returncode == 0, repaired.stdout + repaired.stderr
    assert read_table(root / "tasks.tsv")[0]["inference"] == "computed"
    assert json.loads(damaged.read_text())["pae"] == [[0, 3], [4, 0]]
    damaged.write_text(damaged.read_text().replace("[0, 3]", "[0, 8]"))
    assert run_cli(tmp_path, *args).returncode == 0
    assert read_table(root / "tasks.tsv")[0]["inference"] == "computed"


def test_mislabelled_multimer_is_neither_reused_nor_scored_as_monomer(tmp_path):
    args = (*pair_args(tmp_path), "--model", "af2m")
    make_runner(tmp_path / "cf-af2", FAKE_CUDA)
    assert run_cli(tmp_path, *args).returncode == 0
    root = tmp_path / "out/infer"
    (root / "af2m").rename(root / "af2")
    manifest = root / "af2/prediction.json"
    record = json.loads(manifest.read_text())
    assert record["checkpoint"] == "model_1_multimer_v3"
    record["model"] = "af2"
    manifest.write_text(json.dumps(record))
    for command in ((*args[:-1], "af2"), ("score", "-i", str(root), "-o", "rescored.csv")):
        result = run_cli(tmp_path, *command)
        assert result.returncode == 1
        assert "model_1_multimer_v3" in result.stdout + result.stderr
        assert "model_1_ptm" in result.stdout + result.stderr
        assert json.loads(manifest.read_text()) == record


def test_screen_rejects_mislabelled_multimer_before_evaluation(tmp_path):
    from scripts.screen_evaluation import evaluate

    (tmp_path / "pair_plan.json").write_text("{}")
    (tmp_path / "screen_metrics.json").write_text(json.dumps({
        "screen_complete": True, "model": "af2", "checkpoint": "model_1_multimer_v3",
    }))
    with pytest.raises(ValueError, match="model_1_multimer_v3.*model_1_ptm"):
        evaluate(tmp_path)


def test_upgrade_legacy_cache_and_detect_stale_weights_and_reports(tmp_path):
    from scripts import config

    weights = tmp_path / "weights"
    weight = weights / config.MODELS["boltz-2"].weight_files[0]
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"old")
    args = (*pair_args(tmp_path), "--model", "boltz-2", "--weights-dir", str(weights))
    make_runner(tmp_path / "cf-af3", FAKE_CUDA)
    assert run_cli(tmp_path, *args).returncode == 0
    root = tmp_path / "out"
    manifest = root / "infer/boltz-2/prediction.json"
    original = json.loads(manifest.read_text())
    manifest.write_text(json.dumps({k: v for k, v in original.items() if k not in ("artifacts", "weights")}))
    report = root / "score/boltz-2/fold_10_10.txt"
    good = report.read_text()
    report.write_text(good.replace("0.100000", "0.900000"))
    assert report.read_text() != good
    assert run_cli(tmp_path, *args).returncode == 0
    assert report.read_text() == good
    assert read_table(root / "tasks.tsv")[0]["inference"] == "reused"
    assert json.loads(manifest.read_text()) == original
    weight.write_bytes(b"new")
    assert run_cli(tmp_path, *args).returncode == 0
    assert read_table(root / "tasks.tsv")[0]["inference"] == "computed"
    assert len(list((root / "infer").glob(".colabfold-invalid-*"))) == 1


def test_native_unknown_residue_preserves_token_mapping(tmp_path):
    (tmp_path / "input.tsv").write_text("X G\n")
    code = FAKE_CUDA.replace('"G:G"', '"X:G"').replace('first_residue = "GLY"', 'first_residue = "UNK"')
    make_runner(tmp_path / "cf-af2", code.replace("N   GLY A", "CB  UNK A"))
    result = run_cli(tmp_path, "infer", "--no-msa", "-i", "input.tsv", "--model", "af2", "--cuda-dir", ".", "-o", "out")
    assert result.returncode == 0, result.stderr
    assert calc_ipsae(tmp_path / "out", tmp_path / "scores.csv").loc["af2", "ipsae"] == 0.1
