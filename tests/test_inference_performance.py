"""Offline regression tests for native dispatch, caching and CPU/GPU scheduling."""

import ast
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from textwrap import indent
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import bench, bench_batch, config
from scripts.bench_batch import run_predictions
from scripts.calc_ipsae import calc_ipsae
from scripts.run_report import predictions
from test_infer_cuda import FAKE_CUDA, make_inputs, make_runner, read_table, run_cli, serve_msa


def group_backend(root, binary):
    # The usual fixture handles one output. A grouped wrapper writes the per-seed
    # samples and deliberately never writes an AF3 winner for the wrapper to use.
    writer = FAKE_CUDA[FAKE_CUDA.index('assert flags["--sequence"]'):]
    preamble = '''
import json
import sys
from pathlib import Path

here = Path(sys.argv[0]).parent
runner = Path(sys.argv[0]).name
if sys.argv[1:] == ["--help"]:
    print("--batch=<file> --seeds=a,b --seed=N")
    sys.exit()

def write(flags):
'''
    runner = '''
args = dict(a.split("=", 1) for a in sys.argv[1:])
jobs = []
if "--batch" in args:
    for line in Path(args["--batch"]).read_text().splitlines():
        out, *fields = line.split()
        jobs.append({**args, **dict(a.split("=", 1) for a in fields), "--out": out})
else:
    jobs.append(args)
with (here / "calls").open("a") as stream:
    print(json.dumps([runner, [j.get("--seeds", j.get("--seed")) for j in jobs]]), file=stream)
for i, flags in enumerate(jobs):
    seeds = flags.get("--seeds", flags.get("--seed")).split(",")
    for k, seed in enumerate(seeds):
        f = flags.copy()
        if runner == "cf-af3":
            f["--seeds"] = seed
            if len(seeds) > 1:
                path = Path(f["--out"])
                f["--out"] = str(path.with_stem(f"{path.stem}_seed{seed}_sample0"))
        if (here / "interrupted").exists() and (i or k):
            # Three nonempty files alone do not prove the result is complete.
            write(f)
            p = Path(f["--out"])
            p.with_name(p.stem + "_confidences.json").write_text('{"pae": [[1]]}')
            sys.exit(7)
        write(f)
        if runner == "cf-af3":
            path = Path(f["--out"])
            header = f"data_{path.stem}\\n#\\n_entry.id {path.stem}"
            path.write_text(path.read_text().replace("data_test", header))
'''
    # Escape multiline PDB/CIF literals before indenting the fixture as a function.
    body = ast.unparse(ast.parse(writer))
    make_runner(root / binary, preamble + indent(body, "    ") + runner)


def calls(tmp_path):
    return [json.loads(line) for line in (tmp_path / "calls").read_text().splitlines()]


def pair_args(tmp_path):
    make_inputs(tmp_path)
    path = tmp_path / "shared, msa/legacy/0.a3m"
    path.parent.mkdir(parents=True)
    path.write_text(">q\nG\n")
    return ("run", "-q", "query.fa", "-t", "target.fa", "--result-dir", "out",
            "--cuda-dir", ".", "--msa-dir", "shared, msa", "--msa-server", "http://127.0.0.1:1")


def test_all_models_native_calls_and_cached_seed_subsets(tmp_path):
    from test_bench_pairs import apple_backend
    apple_backend(tmp_path)
    args = (*pair_args(tmp_path), "--model", "all", "--simplefold2-python", str(tmp_path / "apple"))
    for binary in ("cf-af2", "cf-af3", "cf-ef2"):
        group_backend(tmp_path, binary)
    run = run_cli(tmp_path, *args, "--seed", "11", "22", "33")
    assert not run.returncode, run.stdout + run.stderr
    records = calls(tmp_path)
    assert len(records) == 19
    for seed in ("11", "22", "33"):
        assert records.count(["cf-af2", [seed]]) == 2
        # Protenix ranks five samples per seed. Keep each winner separate.
        assert records.count(["cf-af3", [seed]]) == 2
    assert records.count(["cf-af3", ["11,22,33"]]) == 3
    assert records.count(["cf-ef2", ["11", "22", "33"]]) == 4
    rows = read_table(tmp_path / "out/tasks.tsv")
    assert len(rows) == 3 * len(config.MODELS) and all(r["status"] == "ok" for r in rows)
    for row in rows:
        folder = tmp_path / "out/infer" / row["job"]
        summary = json.loads((folder / config.CONFIDENCE_SUMMARY_FILENAME).read_text())
        if row["model"] == "simplefold2":
            assert summary["mean_plddt"] == 90 and row["ipsae"]
            assert json.loads((folder / "prediction.json").read_text())["parameters"]["seed"] == int(row["seed"])
            continue
        flag = "--seeds" if summary["runner"] == "cf-af3" else "--seed"
        assert summary["arguments"][flag] == row["seed"]
        if summary["runner"] == "cf-af3":
            assert (folder / "fold.cif").read_text().startswith("data_fold\n#\n_entry.id fold\n")
        assert json.loads((folder / "prediction.json").read_text())["parameters"]["seed"] == int(row["seed"])
    assert not list((tmp_path / "out/infer").glob(".colabfold-*"))
    assert not (tmp_path / "shared, msa/hash_dir_map.tsv").exists()
    extended = run_cli(tmp_path, *args, "--seed", "11", "44", "22", "55")
    assert not extended.returncode, extended.stdout + extended.stderr
    added = calls(tmp_path)[len(records):]
    assert added.count(["cf-af3", ["44,55"]]) == 3
    assert added.count(["cf-ef2", ["44", "55"]]) == 4
    assert sum(row["inference"] == "reused" for row in read_table(tmp_path / "out/tasks.tsv")) == 2 * len(config.MODELS)
    assert len((tmp_path / "out/score/scores.csv").read_text().splitlines()) == 1 + 5 * len(config.MODELS)
    assert [r.split()[0] for r in (tmp_path / "requests").read_text().splitlines()] == ["11,22,33", "44,55"]


@pytest.mark.parametrize("binary,model", [("cf-af3", "boltz-2"), ("cf-ef2", "esmfold2")])
def test_interrupted_group_only_retries_incomplete_result(tmp_path, binary, model):
    args = (*pair_args(tmp_path), "--model", model)
    group_backend(tmp_path, binary)
    (tmp_path / "interrupted").touch()
    result = run_cli(tmp_path, *args, "--seed", "6", "9")
    assert not result.returncode, result.stdout + result.stderr
    assert len(calls(tmp_path)) == 2 and calls(tmp_path)[-1] == [binary, ["9"]]
    assert all(row["status"] == "ok" for row in read_table(tmp_path / "out/tasks.tsv"))
    serial = run_cli(tmp_path, *args, "--seed", "10", "11", "--seed-batch-size", "1")
    assert not serial.returncode, serial.stdout + serial.stderr
    assert calls(tmp_path)[-2:] == [[binary, ["10"]], [binary, ["11"]]]


def test_run_scores_while_next_model_runs(tmp_path):
    args = (*pair_args(tmp_path), "--model", "af2", "--model", "esmfold2", "--score-workers", "1")
    make_runner(tmp_path / "cf-af2", FAKE_CUDA)
    make_runner(tmp_path / "cf-ef2", '''
from pathlib import Path
import sys, time
report = Path(sys.argv[0]).parent / "out/score/af2/fold_10_10.txt"
deadline = time.monotonic() + 8
while not report.exists() and time.monotonic() < deadline:
    time.sleep(0.02)
assert report.exists()
''' + FAKE_CUDA)
    result = run_cli(tmp_path, *args)
    assert not result.returncode, result.stdout + result.stderr
    assert "Submitted during inference: 2" in (tmp_path / "out/score.log").read_text()


def test_shared_cache_is_read_only_and_only_missing_chains_are_fetched(tmp_path):
    make_inputs(tmp_path)
    (tmp_path / "target.fa").write_text(">t\nV\n")
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "0.a3m").write_text(">q\nG\n")
    make_runner(tmp_path / "cf-af3", FAKE_CUDA.replace('GLY B', 'VAL B').replace('"G:G"', '"G:V"').replace('== "G"', 'in ("G", "V")'))
    with serve_msa() as server:
        run = run_cli(tmp_path, "run", "-q", "query.fa", "-t", "target.fa", "--model", "boltz-2",
                      "--cuda-dir", ".", "--msa-dir", "shared", "--msa-server", server.url, "-o", "out")
        assert not run.returncode, run.stdout + run.stderr
        assert server.submitted == ["V"]
    assert list(shared.iterdir()) == [shared / "0.a3m"]
    assert len(list((tmp_path / "out/msa").rglob("0.a3m"))) == 2


@pytest.mark.parametrize("resident", [True, False])
def test_all_models_order_uncached_complexes_by_total_length(tmp_path, monkeypatch, resident):
    refs = {Path(name): SimpleNamespace(sequences=seqs) for name, seqs in [
        ("long", ("G", "AAAAA")), ("tie1", ("AA", "G", "G")),
        ("short", ("G", "G")), ("tie2", ("G", "AAA")),
    ]}
    jobs = list(predictions(["all"], [8, 3]))
    rows = {p: [dict(status="pending") for _ in jobs] for p in refs}
    args = SimpleNamespace(no_msa=True, seed_batch_size=1, batch_size=3)
    requests = []

    def backend(model, args, runners):
        return SimpleNamespace(model=model, metadata=lambda: dict(checkpoint=model, weights_dir=str(tmp_path)),
                               limits=lambda capabilities, count, width: (count, width))

    def worker(current, runner, devices):
        if not resident:
            return None
        kind = bench_batch.BatchWorker if runner.model == config.SIMPLEFOLD2 else bench_batch.LocalFoldWorker
        return Mock(spec=kind, model=runner.model)

    def record(executor, groups, *args, **kwargs):
        for group in groups:
            for fold in group:
                requests.append((executor.model, fold.reference.name, fold.seed))
                yield fold, "resident" if resident else "individual", None

    monkeypatch.setattr(bench_batch, "resolve_backend", backend)
    monkeypatch.setattr(bench_batch, "select_worker", worker)
    monkeypatch.setattr(bench_batch, "resident_folds", record)
    monkeypatch.setattr(bench_batch, "dispatch_folds", record)
    run_predictions(tmp_path, refs, rows, jobs, {}, args)
    assert requests == [(model, name, seed) for model in config.MODELS
                        for name in ("short", "tie1", "tie2", "long") for seed in (8, 3)]
    assert [p.name for p in refs] == ["long", "tie1", "short", "tie2"]


def test_bench_packs_sparse_misses_and_recovers_partial_batch(tmp_path):
    group_backend(tmp_path, "cf-af3")
    (tmp_path / "interrupted").touch()
    alignment = tmp_path / "0.a3m"
    alignment.write_text(">g\nG\n")
    args = SimpleNamespace(cuda_dir=tmp_path, weights_dir=tmp_path, batch_size=2, seed_batch_size=8)
    jobs = list(predictions(["boltz-2"], [42]))

    def predict(indices):
        refs = {Path(f"x{i}.pdb"): SimpleNamespace(sequences=("G", "G")) for i in indices}
        rows = {path: [dict(reference=path.name, status="pending")] for path in refs}
        run_predictions(tmp_path, refs, rows, jobs, {"G": alignment}, args)
        return [entries[0]["inference"] for entries in rows.values()]

    assert predict([0, 2]) == ["native_batch", "individual"]
    assert calls(tmp_path) == [["cf-af3", ["42", "42"]], ["cf-af3", ["42"]]]
    (tmp_path / "interrupted").unlink()
    assert predict(range(4)) == ["reused", "native_batch", "reused", "native_batch"]
    assert calls(tmp_path)[-1] == ["cf-af3", ["42", "42"]]
    jobs[:] = list(predictions(["boltz-2"], [42, 43, 44]))
    # Check the same seed-group output mapping with several reference cases.
    paths = [Path("x0.pdb"), Path("x1.pdb")]
    refs = {path: SimpleNamespace(sequences=("G", "G")) for path in paths}
    rows = {p: [dict(reference=p.name, status="pending") for _ in jobs] for p in refs}
    run_predictions(tmp_path, refs, rows, jobs, {"G": alignment}, args)
    assert calls(tmp_path)[-1] == ["cf-af3", ["43,44", "43,44"]]
    assert all([r["inference"] for r in entries] == ["reused", "native_batch", "native_batch"] for entries in rows.values())


def test_bench_stages_overlap_and_preserve_order(tmp_path, monkeypatch):
    refs = {Path(f"{s}.pdb"): SimpleNamespace(sequences=(s, s)) for s in ("A", "G")}
    rows = {p: [dict(reference=p.name, model="af2", seed=0, status="pending")] for p in refs}
    starting = Event()
    both_scoring = Barrier(2, timeout=5)

    def prepare(root, references, args, accept):
        for seq in ("G", "A"):
            file = root / (seq + ".a3m")
            file.write_text(f">q\n{seq}\n")
            accept([file])
            if seq == "G":
                assert starting.wait(5), "the first score was blocked on an unrelated MSA"
        return ""

    def predict(root, ready, rows, jobs, alignments, args, *, on_ready, cache, cancelled, progress):
        for path in ready:
            rows[path][0].update(status="predicted", prediction=path.name)
            on_ready(path)

    def score(binary, predicted, native, ref, log):
        starting.set()
        both_scoring.wait()
        return {"DockQ": 1.0}, [{"chain1": "A", "chain2": "B"}]

    monkeypatch.setattr(bench, "prepare_msa", prepare)
    monkeypatch.setattr(bench, "run_predictions", predict)
    monkeypatch.setattr(bench, "dockq_score", score)
    details = []
    bench.run_pipeline(tmp_path, refs, rows, [0], SimpleNamespace(score_workers=2), "DockQ", details)
    assert [r["reference"] for r in details] == ["A.pdb", "G.pdb"]
    assert all(rs[0]["status"] == "ok" for rs in rows.values())


def test_score_cache_tracks_npz_sidecars_and_missing_reports(tmp_path):
    folder = tmp_path / "pae-root" / "sample"
    folder.mkdir(parents=True)
    (folder / "sample.cif").write_text(FAKE_CUDA.split('out.write_text("""')[1].split('"""')[0])
    np.savez(folder / "pae_sample.npz", pae=np.array([[0, 3], [4, 0]], dtype=np.float32))
    plddt = folder / "plddt_sample.npz"
    conf = folder / "confidence_sample.json"

    def score():
        return calc_ipsae(str(folder.parent), str(tmp_path / "scores.csv")).loc["sample"]

    low = score()
    np.savez(plddt, plddt=np.ones(2))
    high = score()
    assert high.pdockq2 > low.pdockq2
    conf.write_text(json.dumps({"pair_chains_iptm": {"0": {"1": 0.91}, "1": {"0": 0.91}}}))
    assert score().pdockq == high.pdockq
    assert "0.910" in (folder / "sample_10_10.txt").read_text()
    byres = folder / "sample_10_10_byres.txt"
    byres.unlink()
    score()
    assert byres.exists()
    np.savez(plddt, plddt=np.zeros(2))
    assert score().pdockq2 == low.pdockq2
    plddt.unlink()
    assert score().pdockq2 == low.pdockq2


def test_scoring_thread_defaults_respect_explicit_settings(monkeypatch):
    from scripts.utils import scoring_environment

    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    values = scoring_environment()
    assert values["OPENBLAS_NUM_THREADS"] == "1" and values["OMP_NUM_THREADS"] == "3"


def test_score_contact_boundaries_and_equivalent_thresholds(tmp_path):
    directory = tmp_path / "predictions" / "sample"
    directory.mkdir(parents=True)
    structure = FAKE_CUDA.split('out.write_text("""')[1].split('"""')[0]
    (directory / "sample.cif").write_text(structure.replace("3.8", "8.0"))
    np.savez(directory / "pae_sample.npz", pae=np.array([[0, 10], [10, 0]], dtype=np.float32))
    output = tmp_path / "scores.csv"
    row = calc_ipsae(directory.parent, output).loc["sample"]
    # ipSAE and reactifpTM use strict cutoffs. pDockQ and cLIS include contacts at 8 angstroms.
    assert row.ipsae == row.reactifptm == 0
    assert row.pdockq > 0 and row.clis == pytest.approx(1 / 6, abs=1e-6)
    report = directory / "sample_10_10.txt"
    original = report.stat().st_mtime_ns
    calc_ipsae(directory.parent, output, 10.0, 10.0)
    assert report.stat().st_mtime_ns == original
    assert calc_ipsae(directory.parent, output, 10.1, 10.0).loc["sample"].ipsae > 0


def test_fasta_and_a3m_readers_handle_wrapped_records(tmp_path):
    from scripts.msa_cache import a3m_query
    from scripts.trim_disorder import alignment_rows
    from scripts.utils import protein_records, read_fasta

    path = tmp_path / "wrapped.fa"
    path.write_text(">one description\r\ng a\r\nT\tA\r\n>two\r\nx\r\n")
    assert protein_records(path) == [("one", "GATA"), ("two", "X")]
    assert read_fasta(path) == (["one description", "two"], ["gaTA", "x"])
    path.write_text("# metadata\n>chain annotation\nGA\nTA\n>hit full header\nGaA-T\n")
    assert list(alignment_rows(path, "GATA")) == [
        ("chain annotation", "GATA", "GATA"), ("hit full header", "GaA-T", "GA-T")]
    path.write_text("# metadata\n\n>q\nG A\nT\tA\n>ignored\nA--C\n")
    assert a3m_query(path) == "GATA"
    path.write_text(">empty\n>second\nGA\n")
    assert a3m_query(path) is None
    with pytest.raises(ValueError, match="ungapped"):
        protein_records(path)


def test_esm_stages_only_load_on_cache_miss(tmp_path, monkeypatch):
    from scripts import esmfold2_embed as embed, esmfold2_fold as fold

    calls = []
    result = SimpleNamespace(complex=SimpleNamespace(to_mmcif=lambda: "data_test\n"),
                             pae=np.ones((2, 2)), plddt=np.ones(2), ptm=0.8)

    class Model:
        device = "cpu"

        @classmethod
        def from_pretrained(cls, model, **kwargs):
            calls.append(model)
            return cls()

        def to(self, device):
            return self

        def eval(self):
            return self

        def load_esmc(self, path, **kwargs):
            calls.append(path)

        def _compute_lm_hidden_states(self, *args):
            return np.ones((1, 2))

        def __call__(self, **kwargs):
            return result

    features = dict.fromkeys(["input_ids", "asym_id", "residue_index", "mol_type", "token_attention_mask"])
    builder = SimpleNamespace(prepare_input=lambda *a, **kw: (features, []), decode=lambda out, *a, **kw: out)
    for module in (embed, fold):
        monkeypatch.setattr(module, "import_esm", lambda: {"ESMFold2Model": Model, "pkg": None})
        monkeypatch.setattr(module, "make_builder", lambda *args: builder)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(no_grad=nullcontext,
                                                           cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr(embed, "build_spi", lambda *a, **kw: None)
    monkeypatch.setattr(embed, "save_embed_cache", lambda path, **kwargs: path.write_bytes(b"embedding"))
    monkeypatch.setattr(fold, "load_embed_cache", lambda *args: dict(features={}, chain_infos=[], lm_hidden_states=1))
    make_inputs(tmp_path)
    inputs = dict(query_file=tmp_path / "query.fa", target_file=tmp_path / "target.fa", output_dir=tmp_path / "embeds",
                  model_path="model", esmc_path="lm", ccd_cache=None, a3m_dir=None, use_msa=False, seed=None,
                  device="cpu", esmc_precision="bf16", max_msa_sequences=1, overwrite=False)
    options = dict(embed_dir=inputs["output_dir"], output_dir=tmp_path / "fold", model_path="model", ccd_cache=None,
                   device="cpu", num_loops=2, num_sampling_steps=1, num_diffusion_samples=1, seed=None,
                   lm_dropout=0.0, chunk_size=None, overwrite=False)
    assert embed.run_embed(**inputs) == fold.run_fold(**options) == 0
    assert calls == ["model", "lm", "model"]
    calls.clear()
    with monkeypatch.context() as offline:
        offline.setitem(sys.modules, "torch", None)
        assert embed.run_embed(**inputs) == fold.run_fold(**options) == 0
        assert embed.run_embed(**{**inputs, "seed": 12}) == 1
        assert fold.run_fold(**{**options, "num_loops": 8}) == 1
    assert not calls
    plddt = next(options["output_dir"].glob("*/plddt_*.npz"))
    plddt.write_bytes(b"truncated")
    result.plddt = None
    assert fold.run_fold(**options) == 0
    assert not plddt.exists() and calls == ["model"]
    # A damaged embedding must be regenerated and its dependent fold must not be reused silently.
    next(inputs["output_dir"].glob("*.pt")).write_bytes(b"broken")
    assert embed.run_embed(**inputs) == 0
    assert fold.run_fold(**options) == 1
    assert fold.run_fold(**{**options, "overwrite": True}) == 0
    assert calls == ["model", "model", "lm", "model"]


@pytest.mark.parametrize("command,option", [
    ("run", "--score-workers"), ("score", "--score-workers"), ("infer", "--seed-batch-size"),
    ("bench", "--score-workers"), ("bench", "--seed-batch-size"),
])
def test_limits_are_positive(tmp_path, command, option):
    result = run_cli(tmp_path, command, option, "0")
    assert result.returncode == 2 and "expected a positive integer" in result.stderr
