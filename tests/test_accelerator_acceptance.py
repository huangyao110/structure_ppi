"""Opt-in real-backend checks. No GPU, checkpoints or downloads required by normal CI."""

import json
import os

import numpy as np
import pytest

from scripts import config
from scripts.utils import file_sha256
from test_infer_cuda import read_table, run_cli


def inputs(root, *, with_msa=True):
    query, target = (config.DOCTOR_SAMPLE_CHAINS[role] for role in ("query", "target"))
    (root / "q.fa").write_text(f">query\n{query}\n")
    (root / "t.fa").write_text(f">short\n{target}\n>longer\n{target * 3}\n")
    args = ["-q", "q.fa", "-t", "t.fa"]
    if not with_msa:
        return args
    for i, seq in enumerate((query, target, target * 3)):
        directory = root / "cache" / str(i)
        directory.mkdir(parents=True)
        (directory / "0.a3m").write_text(f">sequence\n{seq}\n")
    return [*args, "--msa-offline", "--msa-dir", "cache"]


def measured_run(root, command, args, devices, name):
    out = root / name
    run = run_cli(root, command, *args, "--devices", devices, "-o", str(out))
    assert run.returncode == 0, run.stdout + run.stderr
    metrics = out / ("screen_metrics.json" if command == "screen" else "batch_metrics.json")
    print(name, metrics.read_text())
    return out


def coordinates(path):
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict

    table = MMCIF2Dict(str(path))
    ids = [table["_atom_site." + key] for key in ("label_asym_id", "label_seq_id", "label_atom_id")]
    xyz = np.array([table["_atom_site.Cartn_" + axis] for axis in "xyz"], dtype=float)
    return ids, xyz


def sf_compare(reference, candidate):
    original, trial = (read_table(d / "screen.tsv") for d in (reference, candidate))
    assert len(original) == len(trial) == 2
    for old, new in zip(original, trial, strict=True):
        for key in ("pair", "rank", "selected", "status"):
            assert old[key] == new[key]
        assert float(old["iptm"]) == pytest.approx(float(new["iptm"]), abs=1e-5)
        a, b = reference / old["structure"], candidate / new["structure"]
        ids, coords = coordinates(a)
        other_ids, other_coords = coordinates(b)
        assert ids == other_ids
        np.testing.assert_allclose(coords, other_coords, atol=1e-3, rtol=0)
        scores = [json.loads(next(p.parent.glob("*_confidences.json")).read_text()) for p in (a, b)]
        assert scores[0].keys() == scores[1].keys()
        for field in scores[0]:
            if isinstance(scores[0][field], (float, int)):
                assert scores[0][field] == pytest.approx(scores[1][field], abs=1e-5)
    for path in candidate.rglob("run_metadata.json"):
        metadata = json.loads(path.read_text())
        print(path.name, metadata.get("peak_gpu_memory_gib"), [v["timings"] for v in metadata["queries"].values()])


def labelled_run(root, devices, model, *options):
    (root / "proteins.fa").write_text((root / "q.fa").read_text() + (root / "t.fa").read_text())
    (root / "pairs.tsv").write_text("query\tshort\t1\nquery\tlonger\t0\nquery\tshort\t0\n")
    run = run_cli(root, "bench", "-i", "pairs.tsv", "--fasta", "proteins.fa", "--model", model,
                  "--devices", devices, "--msa-dir", "cache", "--msa-offline", "-o", "labelled", *options)
    assert run.returncode == 0, run.stdout + run.stderr
    table = read_table(root / "labelled/bench.tsv")
    assert [r["label"] for r in table] == ["1", "0", "0"]
    assert list(table[0].values())[3:] == list(table[2].values())[3:]
    assert len(read_table(root / "labelled/bench_tasks.tsv")) == 2
    for row in table:
        for field in ("iptm", "ptm", "mean_plddt", "ipsae", "lis", "pdockq", "pdockq2", "clis", "ilis", "reactifptm"):
            assert np.isfinite(float(row[f"{model}_{field}"]))
    return table[:2]


@pytest.mark.skipif(not os.getenv("STRUCTPPI_TEST_SF2_PYTHON"), reason="requires full SimpleFold2-3B and PLMs")
def test_full_sf2_reference_graph_and_parallel(tmp_path):
    devices = os.getenv("STRUCTPPI_TEST_DEVICES", "0")
    first = devices.split(",")[0]
    args = inputs(tmp_path) + ["--simplefold2-python", os.environ["STRUCTPPI_TEST_SF2_PYTHON"],
                               "--sf-model", "simplefold2_3b", "--top-k", "1", "--offload-plm"]
    reference = measured_run(tmp_path, "screen", [*args, "--sampler", "reference"], first, "reference")
    graph = measured_run(tmp_path, "screen", [*args, "--sampler", "cuda-graph"], first, "graph")
    sf_compare(reference, graph)
    if devices != first:
        parallel = measured_run(tmp_path, "screen", [*args, "--sampler", "cuda-graph"], devices, "parallel")
        sf_compare(reference, parallel)
    table = labelled_run(tmp_path, devices, "simplefold2", "--simplefold2-python",
                         os.environ["STRUCTPPI_TEST_SF2_PYTHON"], "--offload-plm", "--sampler", "cuda-graph")
    scores = {r["target"]: float(r["iptm"]) for r in read_table(graph / "screen.tsv")}
    for row in table:
        assert float(row["simplefold2_iptm"]) == pytest.approx(scores[row["protein2"]], abs=1e-5)


@pytest.mark.skipif(not os.getenv("STRUCTPPI_TEST_SF2_NATIVE"), reason="requires full SimpleFold2 and CUDA toolkit")
def test_sf2_native_screen_and_bench(tmp_path):
    devices = os.getenv("STRUCTPPI_TEST_DEVICES", "0")
    first = devices.split(",")[0]
    options = ["--sampler", "native", "--sf-version", os.getenv("STRUCTPPI_TEST_SF2_VERSION", "3b")]
    if interpreter := os.getenv("STRUCTPPI_TEST_SF2_PYTHON"):
        options.extend(["--simplefold2-python", interpreter])
    args = inputs(tmp_path) + options + ["--top-k", "1"]
    native = measured_run(tmp_path, "screen", args, first, "native")
    if devices != first:
        sf_compare(native, measured_run(tmp_path, "screen", args, devices, "parallel"))
    metadata = json.loads((native / "simplefold2/run_metadata.json").read_text())
    assert metadata["structure_engine"] == "structppi-cuda"
    scores = {r["target"]: float(r["iptm"]) for r in read_table(native / "screen.tsv")}
    for row in labelled_run(tmp_path, devices, "simplefold2", *options):
        assert float(row["simplefold2_iptm"]) == pytest.approx(scores[row["protein2"]], abs=1e-5)


@pytest.mark.skipif(not os.getenv("STRUCTPPI_TEST_AF_CUDA_DIR"), reason="requires native cf-af3 and Boltz-2 weights")
def test_real_native_batch_and_parallel(tmp_path):
    devices = os.getenv("STRUCTPPI_TEST_DEVICES", "0")
    first = devices.split(",")[0]
    args = inputs(tmp_path) + ["--model", "boltz-2", "--cuda-dir", os.environ["STRUCTPPI_TEST_AF_CUDA_DIR"]]
    serial = measured_run(tmp_path, "run", [*args, "--batch-size", "1"], first, "serial")
    batch = measured_run(tmp_path, "run", args, devices, "batch")
    original, trial = (read_table(d / "pair_tasks.tsv") for d in (serial, batch))
    assert len(original) == len(trial) == 2
    for old, new in zip(original, trial, strict=True):
        for key in ("pair", "job", "seed", "status", "ipsae"):
            assert old[key] == new[key]
        a, b = serial / old["structure"], batch / new["structure"]
        for name in (config.STRUCTURE_CIF, config.CONFIDENCE_FILENAME, config.CONFIDENCE_SUMMARY_FILENAME):
            assert file_sha256(a.parent / name) == file_sha256(b.parent / name)
    table = labelled_run(tmp_path, devices, "boltz-2", "--cuda-dir", os.environ["STRUCTPPI_TEST_AF_CUDA_DIR"])
    for row, task in zip(table, trial, strict=True):
        assert float(row["boltz-2_ipsae"]) == float(task["ipsae"])


@pytest.mark.skipif(not os.getenv("STRUCTPPI_TEST_ESM_PYTHON"), reason="requires ESMFold2 Python and ESMC weights")
def test_python_esmfold2_embedding_reuse_and_scores(tmp_path):
    for name, seq in config.DOCTOR_SAMPLE_CHAINS.items():
        (tmp_path / f"{name}.fa").write_text(f">{name}\n{seq}\n")
    opts = ["--model", "esmfold2", "--backend", "python", "--esm-python", os.environ["STRUCTPPI_TEST_ESM_PYTHON"],
            "--esm-cache-dir", "embeddings", "--no-msa"]
    pair = ["-q", "query.fa", "-t", "target.fa"]
    run = run_cli(tmp_path, "run", *pair, *opts, "--seed", "1", "2", "-o", "direct")
    assert run.returncode == 0, run.stdout + run.stderr
    cached, = (tmp_path / "embeddings").glob("*.pt")
    stamp = cached.stat().st_mtime_ns
    run = run_cli(tmp_path, "screen", *pair, *opts, "--seed", "1", "--top-k", "1", "-o", "ranking")
    assert run.returncode == 0, run.stdout + run.stderr
    assert cached.stat().st_mtime_ns == stamp and "skip (cached)" in (tmp_path / "ranking/infer.log").read_text()
    raw = json.loads((tmp_path / "direct/infer/esmfold2_seed-1/fold_summary_confidences.json").read_text())
    assert float(read_table(tmp_path / "ranking/screen.tsv")[0]["iptm"]) == pytest.approx(raw["iptm"], abs=1e-5)


@pytest.mark.skipif(not os.getenv("STRUCTPPI_TEST_CONTACT_CUDA_DIR"), reason="requires contact-only CUDA and both weights")
def test_real_contact_maps_skip_structure_and_resume(tmp_path):
    args = inputs(tmp_path, with_msa=False) + ["--contacts", "--cuda-dir", os.environ["STRUCTPPI_TEST_CONTACT_CUDA_DIR"]]
    devices = os.getenv("STRUCTPPI_TEST_DEVICES", "0")
    out = measured_run(tmp_path, "screen", args, devices, "contacts")
    rows = read_table(out / "screen.tsv")
    assert [r["model"] for r in rows] == list(config.CONTACT_MODELS) * 2
    assert not any(f.suffix in {".cif", ".pdb", ".mmcif"} or "confidences" in f.name for f in out.rglob("*"))
    for row in rows:
        path = out / row["contact_map"]
        matrix = np.load(path, allow_pickle=False)
        assert matrix.shape == (int(row["query_length"]), int(row["target_length"]))
        assert matrix.dtype == np.float32 and 0 <= matrix.min() < matrix.max() <= 1
        meta = json.loads(path.with_name(config.PREDICTION_FILENAME).read_bytes())
        assert meta["artifacts"] == {path.name: file_sha256(path)}
    logs = "".join(log.read_text() for log in out.glob("infer*.log"))
    assert logs.count("contact map ") == len(rows)
    assert "diffusion " not in logs.lower() and "mean pLDDT" not in logs
    measured_run(tmp_path, "screen", args, devices, "contacts")
    assert json.loads((out / "screen_metrics.json").read_bytes())["reused"] == len(rows)

    (tmp_path / "all.fa").write_text((tmp_path / "q.fa").read_text() + (tmp_path / "t.fa").read_text())
    (tmp_path / "pairs.tsv").write_text("query longer 1\nquery short 0\n")
    labelled = tmp_path / "labelled"
    run = run_cli(tmp_path, "bench", "pairs", "--mode", "concat", "-i", "pairs.tsv", "--fasta", "all.fa",
                  "--cuda-dir", os.environ["STRUCTPPI_TEST_CONTACT_CUDA_DIR"], "--reuse-from", str(out),
                  "-o", str(labelled))
    assert run.returncode == 0, run.stdout + run.stderr
    assert all(t["inference"] == "reused" for t in read_table(labelled / "bench_tasks.tsv"))
    by_target = {r["protein2"]: r for r in read_table(labelled / "bench.tsv")}
    for row in rows:
        maximum = np.load(out / row["contact_map"], allow_pickle=False).max()
        assert float(by_target[row["target"]][row["model"] + "_score"]) == float(maximum)
