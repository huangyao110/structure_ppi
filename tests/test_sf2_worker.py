"""SimpleFold2 batch lifetime, schedule forwarding and resume compatibility."""

import json
import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from scripts import case_pipeline, sf2_batch, sf2_worker, simplefold2_runner
from scripts.run_report import predictions
from scripts.simplefold2_runner import VERIFIED_CUDA_SOURCES, BatchWorker, compatible_prediction
from test_bench_pairs import apple_backend
from test_infer_cuda import make_inputs, read_table, run_cli


def test_worker_reuses_process_and_changes_inputs(tmp_path):
    # Use the real IPC loop with a light predictor. A failed task must not
    # poison the worker or pin the first batch's path, MSA mode or seed list.
    fake = tmp_path / "worker.py"
    fake.write_text(f"""
import json, os, socket, sys
from pathlib import Path
sys.path.insert(0, {str(Path(sf2_worker.__file__).parent)!r})
from sf2_worker import serve

def run(queries, output, **kwargs):
    Path(output, "received").write_text(json.dumps([queries, kwargs, os.environ["CUDA_VISIBLE_DEVICES"]]))
    return {{"query": {{"error": "incomplete"}} if kwargs["seeds"] == [1] else {{}}}}

with socket.socket(fileno=int(os.environ["_STRUCTPPI_SF2_FD"])) as channel:
    serve(channel, run, "first", sys.argv[1], seeds=[1], msa_mode="single")
""")
    worker = BatchWorker()
    command = [sys.executable, str(fake), str(tmp_path)]
    second = tmp_path / "next"
    second.mkdir()
    try:
        with (tmp_path / "worker.log").open("w") as log:
            assert worker.request(command, ("3",), Event(), log, tmp_path / "first", [1], "single") == 1
            child = worker.child
            assert worker.request(command, ("3",), Event(), log, second / "queries", [2, 5], "provided") == 0
            assert worker.child is child and child.poll() is None
            assert json.loads((second / "received").read_text()) == [
                str(second / "queries"), {"seeds": [2, 5], "msa_mode": "provided"}, "3"
            ]
    finally:
        worker.close()
    assert child.poll() == 0


def test_worker_exit_does_not_block_or_keep_a_dead_process(tmp_path):
    worker = BatchWorker()
    with (tmp_path / "worker.log").open("w") as log, pytest.raises(RuntimeError, match="worker exited"):
        worker.request([sys.executable, "-c", "raise SystemExit(1)"], None, Event(), log,
                       tmp_path / "input", [42], "single")
    assert worker.child is None and worker.channel is None


@pytest.mark.parametrize("models", [["simplefold2"], ["simplefold2", "af2"]])
def test_workers_are_dedicated_to_one_gpu_and_released_at_exit(tmp_path, monkeypatch, models):
    args = SimpleNamespace(device_groups=(("7",), ("3",)), batch_size=1, score_workers=1)
    refs = {Path(str(i)): SimpleNamespace(sequences=("A", "G")) for i in range(5)}
    jobs = list(predictions(models, None))
    rows = {path: [dict(status="pending") for _ in jobs] for path in refs}
    assigned, closed = {}, []
    monkeypatch.setattr(BatchWorker, "close", lambda worker: closed.append(worker))

    def predict(root, ready, rows, jobs, alignments, args, *, devices, cache, **kwargs):
        assert assigned.setdefault(devices, cache.worker) is cache.worker
        for path in ready:
            for row in rows[path]:
                row.update(status="predicted")

    case_pipeline.run_cases(tmp_path, refs, rows, jobs, args, None, None, prepare=None, predict_cases=predict)
    assert set(assigned) == set(args.device_groups)
    if len(models) == 1:
        assert len(set(assigned.values())) == 2 and set(closed) == set(assigned.values())
    else:
        assert set(assigned.values()) == {None} and not closed


def test_small_profiled_run_shares_worker_across_length_groups(tmp_path, monkeypatch):
    from scripts import gpu_profile, gpu_schedule

    args = SimpleNamespace(device_groups=(("0",),), batch_size=16, score_workers=1,
                           gpu_profile=tmp_path / "history.jsonl")
    # The shortest three lengths share a token bin, but the middle one has
    # a deeper MSA. Grouping by shape across the queue would skip over it.
    refs = {}
    shared = tmp_path / "shared.a3m"
    shared.write_text(">query\nG\n")
    for n in (80, 16, 12, 8):
        msa = tmp_path / f"{n}.a3m"
        extra = f">hit\n{'G' * n}\n" if n == 12 else ""
        msa.write_text(f">query\n{'A' * n}\n{extra}")
        refs[Path(str(n))] = SimpleNamespace(sequences=("A" * n, "G"), a3ms=[msa, shared])
    jobs = list(predictions(["simplefold2"], None))
    rows = {p: [dict(status="pending")] for p in refs}
    monkeypatch.setattr(gpu_schedule, "visible_devices", lambda: ["0"])
    monkeypatch.setattr(gpu_profile, "inventory", lambda _: ({"0": "GPU-A"}, {}))
    monkeypatch.setattr(case_pipeline, "profile_signature", lambda *args: ("sf2", 1, {}, 1))
    assigned, closed, order = [], [], []
    monkeypatch.setattr(BatchWorker, "close", lambda worker: closed.append(worker))

    def predict(root, ready, *unused, cache, **kwargs):
        assigned.append(cache.worker)
        order.extend(ready)
        for path in ready:
            rows[path][0].update(status="predicted", inference="individual")

    case_pipeline.run_cases(tmp_path, refs, rows, jobs, args, None, None, prepare=None, predict_cases=predict)
    assert order == [Path(str(n)) for n in (8, 12, 16, 80)]
    assert isinstance(assigned[0], BatchWorker)
    assert assigned == [assigned[0]] * 4 and closed == [assigned[0]]


@pytest.mark.parametrize("seed_limit, external, resident", [(1, None, True), (2, None, False), (1, "custom", False)])
def test_single_case_worker_lifetime_follows_seed_batches(tmp_path, seed_limit, external, resident):
    args = SimpleNamespace(device_groups=(("0",),), score_workers=1, seed_batch_size=seed_limit,
                           simplefold2_python=external)
    refs = {Path("one"): SimpleNamespace(sequences=("A", "G"))}
    jobs = list(predictions(["simplefold2"], [1, 2]))
    rows = {p: [dict(status="pending") for _ in jobs] for p in refs}
    observed = []

    def predict(root, ready, *unused, cache, **kwargs):
        observed.append(cache.worker is not None)

    case_pipeline.run_cases(tmp_path, refs, rows, jobs, args, None, None, prepare=None, predict_cases=predict)
    assert observed == [resident]


@pytest.mark.parametrize("start,end", [(0, 1), (0, 2), (1, 2)])
def test_only_verified_kernel_upgrade_is_compatible(start, end):
    previous, current = VERIFIED_CUDA_SOURCES[start], VERIFIED_CUDA_SOURCES[end]
    old = dict(backend=dict(sampler="native", cuda_source=previous), parameters={"seed": 42})
    new = dict(backend=dict(sampler="native", cuda_source=current), parameters={"seed": 42})
    assert compatible_prediction(old, new)
    assert not compatible_prediction(new, old)
    assert not compatible_prediction(old, dict(new, parameters={"seed": 42, "steps": 50}))
    assert not compatible_prediction(old, dict(new, backend=dict(sampler="native", cuda_source="unknown")))
    assert not compatible_prediction(old, dict(new, backend=dict(new["backend"], model="another")))
    installed = dict(old, binary_mtime_ns=1, backend=dict(old["backend"], backend="script-digest"))
    assert compatible_prediction(installed, dict(installed, binary_mtime_ns=2))
    assert not compatible_prediction(installed, dict(installed, backend=dict(installed["backend"], backend="changed")))


@pytest.mark.parametrize("explicit_steps", [False, True])
def test_resident_upgrade_requires_all_verified_sources(explicit_steps):
    old = dict(sampler="native", model="simplefold2_3b", cuda_source=VERIFIED_CUDA_SOURCES[-1])
    new = dict(old, cuda_source=simplefold2_runner.RESIDENT_CUDA_SOURCE)
    if explicit_steps:
        old["steps"] = new["steps"] = 200
    for key, (before, after) in simplefold2_runner.RESIDENT_SOURCE_UPGRADE.items():
        if key != "worker" or explicit_steps:
            old[key], new[key] = before, after
    compatible = simplefold2_runner.compatible_settings
    assert compatible(old, new) and not compatible(new, old)
    for key in old:
        assert not compatible(dict(old, **{key: "other"}), new)
        assert not compatible(old, dict(new, **{key: "other"}))
    assert not compatible(old, dict(new, steps=50))


def test_reference_conversion_is_scoped_to_one_query(monkeypatch):
    calls = []

    def convert(molecule):
        calls.append(molecule)
        return object()

    transforms = SimpleNamespace(atom_array_from_rdkit=convert)
    chirals = SimpleNamespace(atom_array_from_rdkit=convert)
    monkeypatch.setitem(sys.modules, "atomworks.ml.transforms", SimpleNamespace(chirals=chirals))
    monkeypatch.setitem(sys.modules, "simplefold2.data", SimpleNamespace(transforms=transforms))
    molecule = object()

    def fail(data):
        assert transforms.atom_array_from_rdkit(molecule) is chirals.atom_array_from_rdkit(molecule)
        raise ValueError("invalid input")

    for _ in range(2):
        with pytest.raises(ValueError, match="invalid input"):
            sf2_batch.featurize(SimpleNamespace(featurize=fail), dict(atom_array=None, extra_info=None))
        assert transforms.atom_array_from_rdkit is chirals.atom_array_from_rdkit is convert
    assert calls == [molecule, molecule]


def test_steps_forwarded_and_incompatible_resume_preserves_scores(tmp_path):
    make_inputs(tmp_path)
    apple_backend(tmp_path)
    (tmp_path / "pairs.tsv").write_text("G G 1\n")
    opts = ["--model", "sf2", "--sampler", "reference", "--simplefold2-python", str(tmp_path / "apple")]
    bench = ["bench", "pairs", "--no-msa", "-i", "pairs.tsv", "-o", "pairs", *opts]
    first = run_cli(tmp_path, *bench, "--sf-steps", "50")
    assert first.returncode == 0, first.stderr
    root = tmp_path / "pairs"
    assert json.loads(next(root.rglob("prediction.json")).read_text())["parameters"] == {"steps": 50, "seed": 42}
    original = (root / "bench.tsv").read_bytes()
    repeat = run_cli(tmp_path, *bench, "--sf-steps", "50")
    assert repeat.returncode == 0 and read_table(root / "bench_tasks.tsv")[0]["inference"] == "reused"
    for changed in ([], ["--sf-steps", "100"], ["--sf-steps", "200"]):
        rejected = run_cli(tmp_path, *bench, *changed)
        assert rejected.returncode != 0 and "settings changed" in rejected.stderr
        assert (root / "bench.tsv").read_bytes() == original
    single = run_cli(tmp_path, "run", "-q", "query.fa", "-t", "target.fa", "--no-msa", "-o", "single",
                     *opts, "--sf-steps", "64")
    assert single.returncode == 0, single.stderr
    assert "--sf-steps 64" in (tmp_path / "single/infer.log").read_text()
    assert len((tmp_path / "requests").read_text().splitlines()) == 2


@pytest.mark.parametrize("model,steps", [("af2", "50"), ("sf2", "0"), ("sf2", "4097")])
def test_invalid_sf_steps_rejected_before_startup(tmp_path, model, steps):
    run = run_cli(tmp_path, "bench", "pairs", "-i", "pairs.tsv", "-o", "out",
                  "--model", model, "--sf-steps", steps)
    assert run.returncode == 2 and "--sf-steps" in run.stderr and not (tmp_path / "out").exists()


def test_resident_screen_finishes_each_candidate_before_next_encoder(monkeypatch, tmp_path):
    # The screen keeps a single Apple metadata file for a whole shard.
    torch = SimpleNamespace(cuda=SimpleNamespace(OutOfMemoryError=MemoryError))
    monkeypatch.setitem(sys.modules, "torch", torch)
    events = []

    def stages(worker, query, directory, seeds, mode, force, overlap):
        assert overlap
        events.append((query.name, "encode"))
        yield
        events.append((query.name, "sample"))
        yield
        events.append((query.name, "score"))
        yield {}

    monkeypatch.setattr(sf2_batch, "stages", stages)
    worker = SimpleNamespace(resident_worker=True, can_overlap=lambda tokens: True)
    chain = SimpleNamespace(sequence="G", chain_ids=["A"])
    queries = [SimpleNamespace(name=name, chains=[chain]) for name in ("one", "two")]
    for query in sf2_batch.staged_queries(worker, queries, tmp_path, [42], "single", False):
        assert next(worker.staged) == {}
        events.append((query.name, "done"))
    assert events == [(q.name, stage) for q in queries for stage in ("encode", "sample", "score", "done")]
    assert worker.staged is None


def test_single_query_update_reuses_only_verified_settings():
    sf = simplefold2_runner
    previous = dict(sampler="native", model="simplefold2_3b", steps=200, cuda_source=sf.RESIDENT_CUDA_SOURCE,
                    backend=sf.RESIDENT_SOURCE_UPGRADE["backend"][1],
                    batch_source=sf.RESIDENT_SOURCE_UPGRADE["batch_source"][1])
    current = dict(previous, batch_source=sf.SINGLE_QUERY_SOURCE)
    assert sf.compatible_settings(previous, current)
    assert not sf.compatible_settings(current, previous)
    for key in previous:
        assert not sf.compatible_settings(dict(previous, **{key: "other"}), current)
    assert not sf.compatible_settings(previous, dict(current, steps=50))


def test_gpu_is_released_before_cpu_scoring_finishes(tmp_path, monkeypatch):
    args = SimpleNamespace(device_groups=(("0",),), batch_size=1, score_workers=1)
    refs = {Path(name): SimpleNamespace(sequences=("G", "G")) for name in ("one", "two")}
    jobs = list(predictions(["simplefold2"], None))
    rows = {path: [dict(status="pending")] for path in refs}
    released = Event()
    monkeypatch.setattr(BatchWorker, "close", lambda worker: released.set())

    def predict(root, ready, rows, *args, on_ready, **kwargs):
        for path in ready:
            rows[path][0]["status"] = "predicted"
            on_ready(path)

    def score(path, cancelled):
        assert released.wait(4)
        return path

    scored = case_pipeline.run_cases(tmp_path, refs, rows, jobs, args, score, None,
                                     prepare=None, predict_cases=predict)
    assert list(scored.values()) == list(refs)
