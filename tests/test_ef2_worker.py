"""Exercise LocalFold's file protocol without a CUDA device or model weights."""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from scripts import infer_cuda
from scripts.bench_batch import BatchCache, run_predictions
from scripts.ef2_worker import FP8_ERROR, FP8_FALLBACK, Ef2Worker
from scripts.run_report import predictions
from scripts.workflow import result_directory
from test_infer_cuda import make_inputs, make_runner, read_table, run_cli, serve_msa


# Both the source checkout's two symlinks and the wheel's cf-fetch select the
# featuriser by executable name. Keep its input directory independent of the job.
TOOLS = r'''
from pathlib import Path
import sys
if Path(sys.argv[0]).name == "ef2-featurise":
    flags = dict(x.split("=", 1) for x in sys.argv[2:])
    checkpoint = Path(flags["--fold-bundle"]).name
    if "--a3m" in flags:
        assert not checkpoint.endswith("-fast")
        assert all(Path(p).is_file() for p in flags["--a3m"].split(","))
    folder = Path(sys.argv[1])
    folder.mkdir()
    (folder / "sequence").write_text(flags["--sequence"])
else:
    checkpoint = sys.argv[-1]
    assert checkpoint in ("ef2", "ef2-fast", "ef2.1", "ef2.1-fast")
    weights = Path(sys.argv[1].split("=", 1)[1])
    for name in (checkpoint, "esmc"):
        (weights / name).mkdir(parents=True, exist_ok=True)
        print(checkpoint + ":", weights / name)
'''

SERVER = r'''
from pathlib import Path
import json, os, sys, time
home = Path(sys.argv[0]).parent
if "--help" in sys.argv:
    print("--batch=<file> --seed=N")
    sys.exit(0)
assert sys.argv[1] == "-"
bundle = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--fold-bundle="))
with (home / "checkpoints").open("a") as log:
    print(Path(bundle).name, file=log)
no_fp8 = "--no-fp8" in sys.argv
jobs = Path(next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--serve=")))
deadline = time.monotonic() + 20
warm = False
while time.monotonic() < deadline:
    path = next(jobs.glob("*.job"), None)
    if not path:
        time.sleep(.002)
        continue
    directory, *args = path.read_text().splitlines()
    path.unlink()
    if directory == "quit":
        (home / f"quit-{os.getpid()}").touch()
        sys.exit(0)
    flags = dict(x.split("=", 1) for x in args)
    seq = (Path(directory) / "sequence").read_text()
    seed = int(flags["--seed"])
    assert flags["--passes"] == "4" and flags["--steps"] == "200"
    with (home / "requests").open("a") as stream:
        print(json.dumps([os.getpid(), seq, seed, no_fp8, os.getenv("CUDA_VISIBLE_DEVICES")]), file=stream)
    if (home / "block").exists():
        time.sleep(15)
    if seq == "G:A":
        sys.exit(7)  # unexpected crash without .done
    code = 0
    if seq == "A:G":
        code = 1
        path.with_suffix(".log").write_text("CUDA out of memory")
    elif len(seq) >= 5 and not no_fp8 and (warm or not (home / "fits-cold").exists()):
        code = 1
        path.with_suffix(".log").write_text(FP8_ERROR)
    else:
        out = Path(flags["--out"])
        chains, pos, lines = [], [], []
        for chain, residues in zip("AB", seq.split(":")):
            for n, letter in enumerate(residues, 1):
                aa = {"G": "GLY", "A": "ALA"}[letter]
                chains.append(chain)
                pos.append(n)
                i = len(chains)
                lines.append(f"ATOM  {i:5d}  CA  {aa} {chain}{n:4d}    {i*3.8:8.3f}   0.000   0.000  1.00 90.00           C")
        out.write_text("\n".join(lines) + "\nEND\n")
        size = len(pos)
        out.with_name("fold_confidences.json").write_text(json.dumps(dict(
            token_plddts=[90] * size, pae=[[1] * size] * size, token_chain_ids=chains, token_res_ids=pos)))
        out.with_name("fold_summary_confidences.json").write_text('{"iptm": 0.8, "ptm": 0.7, "mean_plddt":90}')
    path.with_suffix(".tmp").write_text(str(code))
    path.with_suffix(".tmp").replace(path.with_suffix(".done"))
    if code:
        sys.exit(code)
    warm = True
sys.exit(9)
'''


def install(root, *, wheel=False):
    if wheel:
        make_runner(root / "cf-fetch", TOOLS)
    else:
        tools = root / "cpp" / "featurise"
        tools.mkdir(parents=True)
        for name in ("fetch-weights", "ef2-featurise"):
            make_runner(tools / name, TOOLS)
    make_runner(root / "cf-ef2", f"FP8_ERROR = {FP8_ERROR!r}\n" + SERVER)


def requests(root):
    return [json.loads(line) for line in (root / "requests").read_text().splitlines()]


def test_variant_switches_resident_weights_and_preserves_seed_reuse(tmp_path):
    install(tmp_path, wheel=True)
    (tmp_path / "pairs.tsv").write_text("G G 1\n")
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache/0.a3m").write_text(">query\nG\n>hit\nA\n")
    models = {"esmfold2": "ef2", "esmfold2.1": "ef2.1",
              "esmfold2-fast": "ef2-fast", "esmfold2.1-fast": "ef2.1-fast"}
    args = ("bench", "pairs", "-i", "pairs.tsv", "-o", "out", "--seed", "2", "3",
            "--model", *models.values(), "ESMFold2.1", "--cuda-dir", ".", "--weights-dir", "weights",
            "--msa-dir", "cache", "--msa-offline")
    for state in ("resident", "reused"):
        run = run_cli(tmp_path, *args)
        assert run.returncode == 0, run.stdout + run.stderr
        rows = read_table(tmp_path / "out/bench_tasks.tsv")
        assert len(rows) == 8 and all(r["inference"] == state and r["status"] == "ok" for r in rows)
        assert (tmp_path / "checkpoints").read_text().splitlines() == list(models.values())
        for row in rows:
            meta = json.loads((tmp_path / "out" / row["prediction"]).with_name("prediction.json").read_text())
            assert meta["checkpoint"] == row["checkpoint"] == models[row["model"]]
            assert len(meta["alignments"]) == (0 if row["model"].endswith("-fast") else 2)
    calls = requests(tmp_path)
    assert len(calls) == 8 and len({c[0] for c in calls}) == 4


def test_fast_only_skips_msa_and_rejects_explicit_msa(tmp_path):
    install(tmp_path)
    make_inputs(tmp_path)
    args = ("-q", "query.fa", "-t", "target.fa", "--model", "esmfold2.1-fast", "ef2-fast",
            "--cuda-dir", ".", "--weights-dir", "weights")
    with serve_msa() as server:
        for cmd in ("run", "infer"):
            flags = ("--msa-server", server.url) if cmd == "run" else ()
            run = run_cli(tmp_path, cmd, *args, "-o", cmd, *flags)
            assert run.returncode == 0, run.stdout + run.stderr
            assert not (tmp_path / cmd / "msa").exists()
            assert len(list((tmp_path / cmd).rglob("prediction.json"))) == 2
        assert not server.requests
    invalid = run_cli(tmp_path, "run", *args, "-o", "invalid", "--msa")
    assert invalid.returncode == 2 and "sequence only" in invalid.stderr


def test_fast_screen_requests_msa_only_for_shortlisted_sequences(tmp_path):
    install(tmp_path)
    (tmp_path / "q.fa").write_text(">q\nG\n")
    (tmp_path / "t.fa").write_text(">first\nG\n>second\nGG\n")
    with serve_msa() as server:
        args = ("screen", "-q", "q.fa", "-t", "t.fa", "-o", "out", "--top-k", "1",
                "--model", "esmfold2.1-fast", "--refine-model", "esmfold2.1", "ef2-fast",
                "--cuda-dir", ".", "--weights-dir", "weights", "--msa-server", server.url)
        run = run_cli(tmp_path, *args)
        assert run.returncode == 0, run.stdout + run.stderr
        root = tmp_path / "out"
        ranked = list((root / "ranking").rglob("prediction.json"))
        assert len(ranked) == 2 and all(json.loads(f.read_text())["alignments"] == [] for f in ranked)
        refined = [json.loads(f.read_text()) for f in (root / "selected").rglob("prediction.json")]
        assert {r["model"]: len(r["alignments"]) for r in refined} == {"esmfold2.1": 2, "esmfold2-fast": 0}
        assert run_cli(tmp_path, *args, "--msa-offline").returncode == 0
        assert server.submitted == ["G"]
        assert len(requests(tmp_path)) == 4


@pytest.mark.parametrize("wheel", [True, False])
def test_one_server_across_batches_and_selective_fp8_retry(tmp_path, wheel):
    install(tmp_path, wheel=wheel)
    (tmp_path / "pairs.tsv").write_text("GGG GG 1\nG G 1\nGG GG 1\nG GG 0\n")
    args = ("bench", "pairs", "--no-msa", "-i", "pairs.tsv", "-o", "out", "--model", "esmfold2",
            "--cuda-dir", ".", "--weights-dir", "weights", "--batch-size", "1")
    result = run_cli(tmp_path, *args)
    assert result.returncode == 0, result.stdout + result.stderr
    first = requests(tmp_path)
    assert [(seq, fp8_off) for _, seq, _, fp8_off, _ in first] == [
        ("G:G", False), ("G:GG", False), ("GG:GG", False), ("GG:GG", False),
        ("GG:GG", True), ("GGG:GG", True)]
    assert first[0][0] == first[1][0] == first[2][0] != first[3][0] != first[4][0] == first[5][0]
    assert (tmp_path / f"quit-{first[-1][0]}").exists()
    root = tmp_path / "out"
    rows = read_table(root / "bench_tasks.tsv")
    assert all(r["inference"] == "resident" and r["status"] == "ok" for r in rows)
    info = [json.loads((root / r["prediction"]).with_name("prediction.json").read_text()) for r in rows]
    assert [i.get("execution") for i in info] == [FP8_FALLBACK, None, FP8_FALLBACK, None]
    assert [r["protein1"] for r in read_table(root / "bench.tsv")] == ["GGG", "G", "GG", "G"]
    rerun = run_cli(tmp_path, *args)
    assert rerun.returncode == 0 and requests(tmp_path) == first
    assert all(r["inference"] == "reused" for r in read_table(root / "bench_tasks.tsv"))
    assert not list(root.rglob(".colabfold-*"))


def test_warm_sharding_failure_retries_original_precision_before_learning_limit(tmp_path):
    install(tmp_path)
    (tmp_path / "fits-cold").touch()
    (tmp_path / "input.tsv").write_text("G G 0\nGG GG 1\nGGG G 0\n")
    run = run_cli(tmp_path, "bench", "pairs", "--no-msa", "-i", "input.tsv", "-o", "out", "--model", "esmfold2",
                  "--cuda-dir", ".", "--weights-dir", "weights")
    assert run.returncode == 0, run.stderr
    calls = requests(tmp_path)
    assert [r[1] for r in calls] == ["G:G", "GG:GG", "GG:GG", "GGG:G", "GGG:G"]
    assert len({r[0] for r in calls}) == 3 and not any(r[3] for r in calls)
    written = list((tmp_path / "out").rglob("prediction.json"))
    assert len(written) == 3 and all("execution" not in json.loads(p.read_bytes()) for p in written)


def test_real_oom_and_server_crash_do_not_change_precision_or_drop_next_case(tmp_path):
    install(tmp_path)
    (tmp_path / "pairs.tsv").write_text("A G 1\nG A 0\nG G 1\n")
    run = run_cli(tmp_path, "bench", "pairs", "--no-msa", "-i", "pairs.tsv", "-o", "out", "--model", "esmfold2",
                  "--cuda-dir", ".", "--weights-dir", "weights")
    assert run.returncode == 1
    a, b, c = read_table(tmp_path / "out/bench_tasks.tsv")
    assert "out of memory" in a["reason"] and "exit 7" in b["reason"]
    assert c["status"] == "ok"
    assert [(r[1], r[3]) for r in requests(tmp_path)] == [("A:G", False), ("G:A", False), ("G:G", False)]


def test_reuse_from_matches_ordered_sequences_and_rescores(tmp_path):
    install(tmp_path)
    args = ("bench", "pairs", "--no-msa", "--model", "esmfold2", "--cuda-dir", ".", "--weights-dir", "weights")
    (tmp_path / "original.tsv").write_text("G G 0\nG GG 0\nGGG GG 1\n")
    (tmp_path / "new.tsv").write_text("GGG GG 0\nGG G 1\nG GG 1\nG GG 0\n")
    run = run_cli(tmp_path, *args, "-i", "original.tsv", "-o", "prior.tsv")
    assert run.returncode == 0, run.stderr
    before = requests(tmp_path)
    run = run_cli(tmp_path, *args, "-i", "new.tsv", "-o", "out", "--seed", "0",
                  "--reuse-from", "prior.tsv", "--pae-cutoff", "2")
    assert run.returncode == 0, run.stderr
    assert [r[1] for r in requests(tmp_path)[len(before):]] == ["GG:G"]
    rows = read_table(tmp_path / "out/bench_tasks.tsv")
    assert [r["inference"] for r in rows] == ["reused", "resident", "reused"]
    assert [r["label"] for r in read_table(tmp_path / "out/bench.tsv")] == ["0", "1", "1", "0"]
    original = tmp_path / "prior.work/pairs/pair_000000003/infer/esmfold2"
    copied = (tmp_path / "out" / rows[0]["prediction"]).parent
    for path in original.iterdir():
        new = copied / path.name
        assert new.read_bytes() == path.read_bytes() and not new.samefile(path)
    assert json.loads((copied / "prediction.json").read_bytes())["execution"] == FP8_FALLBACK
    assert (copied.parents[1] / "score" / copied.name / "fold_02_10.txt").is_file()
    assert not list((tmp_path / "out").rglob(".colabfold-*"))


def test_reuse_from_skips_bad_outputs_without_repairing_source(tmp_path):
    install(tmp_path)
    (tmp_path / "input.tsv").write_text("G G 0\nGG G 1\nG GG 1\nA GG 1\nA A 1\n")
    args = ("bench", "pairs", "--no-msa", "--model", "esmfold2", "--cuda-dir", ".", "--weights-dir", "weights",
            "-i", "input.tsv")
    assert run_cli(tmp_path, *args, "-o", "prior").returncode == 0
    cases = sorted((tmp_path / "prior/pairs").glob("*/infer/esmfold2"))
    with (cases[0] / "fold_confidences.json").open("ab") as f:
        f.write(b" ")
    pdb = cases[1] / "fold.pdb"
    pdb.write_text(pdb.read_text().replace("3.800", "2.800"))
    link = cases[2] / "fold.cif"
    link.rename(tmp_path / "other.cif")
    link.symlink_to(tmp_path / "other.cif")
    (cases[3] / "fold.pdb").write_text("ATOM  \n")
    before = {p: p.read_bytes() for case in cases for p in case.iterdir()}
    run = run_cli(tmp_path, *args, "-o", "new", "--reuse-from", "prior")
    assert run.returncode == 0, run.stderr
    rows = read_table(tmp_path / "new/bench_tasks.tsv")
    assert [r["inference"] for r in rows] == ["resident"] * 4 + ["reused"]
    assert link.is_symlink() and all(p.read_bytes() == data for p, data in before.items())
    assert not list(tmp_path.rglob(".colabfold-*"))
    calls = requests(tmp_path)
    run = run_cli(tmp_path, *args, "-o", "combined", "--reuse-from", "prior", "--reuse-from", "new")
    assert run.returncode == 0 and requests(tmp_path) == calls
    log = (tmp_path / "combined/infer.log").read_text().splitlines()
    hits = [line for line in log if line.startswith("Reused ")]
    assert sum(f" from {tmp_path}/prior/pairs/" in line for line in hits) == 1
    assert sum(f" from {tmp_path}/new/pairs/" in line for line in hits) == 4
    # A different seed, and a new directory without an explicit source, both compute anew.
    for output, flags in [("seed", ("--reuse-from", "prior", "--seed", "11")), ("fresh", ())]:
        run = run_cli(tmp_path, *args, "-o", output, *flags)
        assert run.returncode == 0, run.stderr
        assert all(r["inference"] == "resident" for r in read_table(tmp_path / output / "bench_tasks.tsv"))


def test_single_pair_seeds_reuse_worker_even_with_seed_limit_one(tmp_path):
    install(tmp_path)
    make_inputs(tmp_path)
    run = run_cli(tmp_path, "infer", "-q", "query.fa", "-t", "target.fa", "--no-msa", "--output", "folds",
                  "--model", "esmfold2", "--cuda-dir", ".", "--weights-dir", "weights",
                  "--seed", "17", "41", "--seed-batch-size", "1")
    assert not run.returncode, run.stdout + run.stderr
    a, b = requests(tmp_path)
    assert a[0] == b[0] and [a[2], b[2]] == [17, 41]


def test_queued_gpu_overlaps_publish_and_locks_release_before_scoring(tmp_path, monkeypatch):
    install(tmp_path)
    devices = ("7",)
    args = SimpleNamespace(cuda_dir=tmp_path, weights_dir=tmp_path / "weights", batch_size=1, device_groups=(devices,))
    jobs = list(predictions(["esmfold2"], [1, 2]))
    cache = BatchCache()
    a3m = tmp_path / "one.a3m"
    a3m.write_text(">a\nG\n")
    published = []
    original = infer_cuda.publish_prediction

    def publish(*args):
        if not published:
            deadline = time.monotonic() + 3
            while len(requests(tmp_path)) < 2 and time.monotonic() < deadline:
                time.sleep(.01)
            assert len(requests(tmp_path)) == 2
        original(*args)
        published.append(args[1])

    def score(path):
        with result_directory(tmp_path / "cases" / path):
            assert len(published) % 2 == 0

    monkeypatch.setattr(infer_cuda, "publish_prediction", publish)
    try:
        for path in [Path("one"), Path("two")]:
            refs = {path: SimpleNamespace(sequences=("G", "G"))}
            rows = {path: [dict(status="pending", infer_seconds="") for _ in jobs]}
            run_predictions(tmp_path, refs, rows, jobs, {"G": a3m}, args, on_ready=score, cache=cache, devices=devices)
            assert all(r["status"] == "predicted" for r in rows[path])
    finally:
        cache.close()
    calls = requests(tmp_path)
    assert len(calls) == 4 and len({r[0] for r in calls}) == 1 and all(r[4] == "7" for r in calls)


def test_cancellation_reaps_blocked_server_and_cleans_temporary_inputs(tmp_path):
    install(tmp_path)
    (tmp_path / "block").touch()
    worker = Ef2Worker.create(tmp_path / "cf-ef2", tmp_path / "weights", None)
    cancel = Event()
    fold = infer_cuda.Fold(("G", "G"), [], tmp_path / "out",
                           {"parameters": {"seed": 0, "passes": 4, "steps": 200}})
    try:
        with ThreadPoolExecutor(1) as pool:
            task = pool.submit(list, infer_cuda.resident_folds(worker, [[fold]], None, cancel))
            deadline = time.monotonic() + 4
            while not (tmp_path / "requests").exists() and time.monotonic() < deadline:
                time.sleep(.01)
            cancel.set()
            with pytest.raises(KeyboardInterrupt):
                task.result(timeout=4)
            pid = requests(tmp_path)[0][0]
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
    finally:
        worker.close()
    assert not worker.root.exists() and not fold.target.exists() and not list(tmp_path.glob(".colabfold-*"))
