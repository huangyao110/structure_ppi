"""GPU-free, esm-free tests for the ESMFold2 -> ipSAE output layout.

Runs under pytest, or standalone: ``python tests/test_esmfold2_layout.py``.
Only numpy is required; the writers must not pull in esm/torch/biopython.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from esmfold2_common import write_ipsae_files, write_result_layout  # noqa: E402


def _synthetic(n_token=5):
    rng = np.random.default_rng(0)
    pae = rng.uniform(0, 30, size=(n_token, n_token)).astype(np.float32)
    plddt = rng.uniform(0, 1, size=(n_token,)).astype(np.float32)  # 0-1 (Boltz ×100)
    pair = np.array([[0.0, 0.7], [0.7, 0.0]], dtype=np.float32)
    return pae, plddt, pair


def test_write_ipsae_files_creates_boltz_layout():
    pae, plddt, pair = _synthetic()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        name = "complex_0001_A_B"
        out = write_ipsae_files(
            root, name,
            cif_str="data_test\n#\n",
            pae=pae, plddt=plddt, pair_chains_iptm=pair, ptm=0.5, iptm=0.6,
        )
        assert out == root / name
        assert (out / f"{name}.cif").exists()

        pae_npz = np.load(out / f"pae_{name}.npz")
        assert "pae" in pae_npz
        assert pae_npz["pae"].shape == (5, 5)
        np.testing.assert_allclose(pae_npz["pae"], pae, rtol=1e-5)

        plddt_npz = np.load(out / f"plddt_{name}.npz")
        assert "plddt" in plddt_npz
        assert plddt_npz["plddt"].shape == (5,)

        conf = json.loads((out / f"confidence_{name}.json").read_text())
        assert conf["ptm"] == 0.5 and conf["iptm"] == 0.6
        # ipSAE reads pair_chains_iptm[str(i)][str(j)]
        assert abs(conf["pair_chains_iptm"]["0"]["1"] - 0.7) < 1e-5


def test_pae_required():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            write_ipsae_files(Path(tmp), "x", cif_str="", pae=None)
        except ValueError as exc:
            assert "PAE" in str(exc)
        else:
            raise AssertionError("expected ValueError when pae is None")


def test_plddt_and_confidence_optional():
    pae, _, _ = _synthetic(3)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        name = "noextra"
        out = write_ipsae_files(root, name, cif_str="x", pae=pae)
        assert (out / f"pae_{name}.npz").exists()
        assert not (out / f"plddt_{name}.npz").exists()
        assert not (out / f"confidence_{name}.json").exists()


class _FakeComplex:
    def __init__(self, cif):
        self._cif = cif

    def to_mmcif(self):
        return self._cif


class _FakeResult:
    """Duck-typed stand-in for MolecularComplexResult (no esm import)."""

    def __init__(self, pae, plddt, pair, ptm, iptm, cif):
        self.complex = _FakeComplex(cif)
        self.pae = pae
        self.plddt = plddt
        self.pair_chains_iptm = pair
        self.ptm = ptm
        self.iptm = iptm


def test_write_result_layout_extracts_primitives():
    pae, plddt, pair = _synthetic(4)
    result = _FakeResult(pae, plddt, pair, 0.42, 0.81, "data_pred\n#\n")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        name = "complex_0002_Q_T"
        out = write_result_layout(root, name, result)
        assert (out / f"{name}.cif").read_text().startswith("data_pred")
        assert np.load(out / f"pae_{name}.npz")["pae"].shape == (4, 4)
        conf = json.loads((out / f"confidence_{name}.json").read_text())
        assert conf["iptm"] == 0.81


def test_result_layout_requires_pae():
    result = _FakeResult(None, None, None, None, None, "x")
    with tempfile.TemporaryDirectory() as tmp:
        try:
            write_result_layout(Path(tmp), "y", result)
        except ValueError as exc:
            assert "PAE" in str(exc)
        else:
            raise AssertionError("expected ValueError when result.pae is None")


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)} tests passed")


if __name__ == "__main__":
    _run_all()
