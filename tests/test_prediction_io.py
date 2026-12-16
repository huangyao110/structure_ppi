"""Validation and cache invariants for native prediction outputs."""

import json
from collections import Counter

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
