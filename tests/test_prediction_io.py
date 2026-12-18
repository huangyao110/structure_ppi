"""Validation and cache invariants for native prediction outputs."""

import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from scripts import calc_ipsae, config, prediction_io
from scripts.utils import file_sha256


@pytest.fixture
def sample(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "fold.pdb").write_text(
        "ATOM      1  CA  GLY A   1       0.000   0.000   0.000  1.00 90.00           C\n"
        "TER\n"
        "ATOM      2  CA  GLY B   1       3.800   0.000   0.000  1.00 95.00           C\n"
        "END\n"
    )
    (work / config.CONFIDENCE_SUMMARY_FILENAME).write_text('{"iptm": 0.7}')
    (work / config.CONFIDENCE_FILENAME).write_text(json.dumps({
        "pae": [[0, 3.5], [4.0, 0]], "contact_probs": [[1, 0.1], [0.1, 1]],
        "token_chain_ids": ["A", "B"], "token_res_ids": [1, 1], "token_plddts": [90, 95],
    }))
    meta = dict(model="esmfold2", weights_dir=str(tmp_path), checkpoint="ef2", parameters={"seed": 0})
    return work, tmp_path / "out", meta, ("G", "G")


@pytest.mark.parametrize("standard", [False, True])
def test_validation_rejects_corrupt_matrices_and_metadata(sample, monkeypatch, standard):
    if standard:
        monkeypatch.setattr(prediction_io, "msgspec", None)
    elif prediction_io.msgspec is None:
        pytest.skip("msgspec unavailable")
    _, target, _, seqs = sample
    prediction_io.publish_prediction(*sample)
    prediction_io.validate_prediction(target, seqs)
    path = target / config.CONFIDENCE_FILENAME
    payload = json.loads(path.read_bytes())
    bad = [{"pae": [[0, v], [4, 0]]} for v in (False, None, "3", -0.01, float("nan"), float("inf"))]
    bad.extend([{"pae": [[1]]}, {"pae": [[1, 2], [3]]}, {"pae": [1, 2]}, {"atom_chain_ids": None},
                {"token_res_ids": [1, 2]}, {"atom_plddts": [101, 90]}, {"token_plddts": None}])
    for change in bad:
        path.write_text(json.dumps({**payload, **change}))
        with pytest.raises(ValueError):
            prediction_io.validate_prediction(target, seqs)
    path.write_bytes(json.dumps(payload).encode()[:-1])
    with pytest.raises(ValueError):
        prediction_io.validate_prediction(target, seqs)


def test_generated_cif_checks_sequences_before_publishing(sample):
    work, target, meta, _ = sample
    with pytest.raises(ValueError, match="mismatched chains"):
        prediction_io.publish_prediction(work, target, meta, ("A", "G"))
    assert not target.exists()


@pytest.mark.parametrize("standard", [False, True])
def test_token_writer_preserves_values_and_rejects_nonfinite(sample, monkeypatch, standard):
    if standard:
        monkeypatch.setattr(prediction_io, "msgspec", None)
    work, target, _, _ = sample
    pae = np.array([[1e-7, 3.14159265], [1.23, 0]], dtype=np.float32)
    args = (work / "fold.pdb", {}, pae, [90.0, 95.0], ["A", "B"], [1, 1])
    prediction_io.write_token_prediction(target, *args)
    path = target / config.CONFIDENCE_FILENAME
    data = json.loads(path.read_bytes())
    assert data["pae"] == pae.tolist()
    assert data == prediction_io.read_confidence(path, 2)
    pae[0, 1] = np.inf
    with pytest.raises(ValueError):
        prediction_io.write_token_prediction(work / "invalid", *args)


@pytest.mark.parametrize("missing", [".", "?"])
def test_unknown_cif_coordinate_cannot_become_zero(tmp_path, missing):
    cif = tmp_path / "bad.cif"
    columns = ("label_asym_id", "label_atom_id", "label_comp_id", "label_seq_id", "Cartn_x", "Cartn_y", "Cartn_z")
    cif.write_text("data_fold\nloop_\n" + "".join(f"_atom_site.{key}\n" for key in columns)
                   + f"A CA GLY 1 {missing} 0 0\n#\n")
    with pytest.raises(ValueError, match="Invalid protein structure"):
        prediction_io.structure_positions(cif, ("G",))


def test_parallel_in_process_reports_do_not_share_cutoffs_or_paths(sample, monkeypatch):
    _, target, _, _ = sample
    prediction_io.publish_prediction(*sample)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("unexpected scorer subprocess"))
    digest = file_sha256(calc_ipsae.ipsae_path)

    def score(index):
        cutoff = 3.5 if index % 2 else 10
        details = target.parent / str(index)
        _, scores, error = calc_ipsae.score_sample(target, cutoff, 10, details, digest)
        assert error is None
        assert scores["ipsae"] == (0.0 if index % 2 else 0.075472)
        assert scores["clis"] == 0.6875
        stem = "fold_3.5_10" if index % 2 else "fold_10_10"
        folder = details / target.name
        assert len((folder / f"{stem}_byres.txt").read_text().splitlines()) == 3
        assert "alias color_B_A" in (folder / f"{stem}.pml").read_text()
        return (folder / f"{stem}.txt").read_bytes()

    with ThreadPoolExecutor(4) as pool:
        reports = list(pool.map(score, range(8)))
    assert len(set(reports)) == 2


def test_score_hashes_each_artifact_once_and_rechecks_on_cache_hit(sample, monkeypatch):
    _, target, _, _ = sample
    prediction_io.publish_prediction(*sample)
    counts = Counter()

    def digest(path):
        counts[path] += 1
        return file_sha256(path)

    monkeypatch.setattr(prediction_io, "file_sha256", digest)
    monkeypatch.setattr(calc_ipsae, "file_sha256", digest)
    args = (target, 10, 10, None, file_sha256(calc_ipsae.ipsae_path))
    artifacts = json.loads((target / config.PREDICTION_FILENAME).read_bytes())["artifacts"]
    for attempt in (1, 2):
        _, scores, error = calc_ipsae.score_sample(*args)
        assert scores and error is None
        assert all(counts[target / name] == attempt for name in artifacts)
    with (target / config.CONFIDENCE_FILENAME).open("ab") as stream:
        stream.write(b" ")
    _, scores, error = calc_ipsae.score_sample(*args)
    assert scores is None and "checksum mismatch" in error
