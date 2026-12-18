import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest

from scripts import bench, case_pipeline, config, gpu_profile, gpu_schedule, infer_cuda, screen
from test_infer_cuda import make_runner, read_table, run_cli
from test_inference_performance import calls, group_backend, pair_args


def test_case_lock_released_while_another_lane_holds_a_duplicate_fd(tmp_path, monkeypatch):
    from scripts.workflow import result_directory

    # A concurrent subprocess can inherit the open file description until exec.
    inherited = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(os, "open", lambda path, flags: os.dup(inherited))
            with result_directory(tmp_path):
                pass
        with result_directory(tmp_path):
            with pytest.raises(RuntimeError, match="Another workflow"), result_directory(tmp_path):
                pass
    finally:
        os.close(inherited)


def test_visible_groups_stay_inside_allocation(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abcd,5,2,-1,7")
    monkeypatch.setattr(gpu_schedule, "cuda_device_count", lambda: 3)
    def groups(devices, width=1, models=("boltz-2",)):
        return gpu_schedule.device_groups(SimpleNamespace(devices=devices, gpus_per_fold=width), models)
    assert groups("2,0", 2) == (("2", "GPU-abcd"),)
    assert groups(None) == (None,)
    for devices, width in [("0,0", 1), ("0,1,2", 2), ("3", 1), ("", 1), (None, 2), ("0", 0)]:
        with pytest.raises(ValueError):
            groups(devices, width)
    with pytest.raises(ValueError, match="supports"):
        groups("0,1", 2, ["opendde-v2"])


@pytest.fixture
def two_gpus(tmp_path, monkeypatch):
    """Use real workflow subprocesses with a test driver that only enumerates devices."""
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("A C compiler is required for the isolated CUDA driver fixture")
    source = "#include <stdlib.h>\n#include <string.h>\nint cuInit(unsigned x){return 0;}\n" + (
        'int cuDeviceGetCount(int *n){*n=strchr(getenv("CUDA_VISIBLE_DEVICES"),44)?2:1; return 0;}\n')
    subprocess.run([cc, "-shared", "-fPIC", "-x", "c", "-", "-o", str(tmp_path / "libcuda.so.1")],
                   input=source, text=True, check=True)
    monkeypatch.setenv("LD_LIBRARY_PATH", str(tmp_path) + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,3")


def test_labelled_bench_shares_devices_and_restores_row_order(tmp_path, two_gpus, monkeypatch):
    from test_bench_pairs import apple_backend
    from test_pair_batch import setup_batch

    monkeypatch.setenv("STRUCTPPI_PROGRESS", "1")
    setup_batch(tmp_path)
    apple_backend(tmp_path)
    (tmp_path / "test.tsv").write_text("G\tC\t1\nG\tA\t0\nG\tC\t0\n")
    run = run_cli(tmp_path, "bench", "--no-msa", "-i", "test.tsv", "-o", "out", "--devices", "1,0", "--cuda-dir", ".",
                  "--model", "simplefold2", "--model", "boltz-2", "--simplefold2-python", str(tmp_path / "apple"))
    root = tmp_path / "out"
    assert run.returncode == 0, run.stderr + (root / "bench_tasks.tsv").read_text()
    assert "4/4" in run.stderr and "Inference:" not in (root / "bench.log").read_text()
    table = read_table(root / "bench.tsv")
    assert [(r["protein2"], r["label"]) for r in table] == [("C", "1"), ("A", "0"), ("C", "0")]
    tasks = read_table(root / "bench_tasks.tsv")
    assert len(tasks) == 4
    for model in ("simplefold2", "boltz-2"):
        logs = [(root / row["log"]).read_text() for row in tasks if row["model"] == model]
        assert all(any(f"CUDA_VISIBLE_DEVICES={device}" in log for log in logs) for device in ("5", "3"))


def test_simplefold2_gpu_profile_consistent_across_commands(tmp_path, two_gpus):
    from test_bench_pairs import apple_backend
    from test_infer_cuda import make_inputs

    make_inputs(tmp_path)
    apple_backend(tmp_path)
    (tmp_path / "pairs.tsv").write_text("G\tG\t1\n")
    args = ["--model", "simplefold2", "--devices", "0", "--gpu-profile", "gpu.jsonl",
            "--simplefold2-python", str(tmp_path / "apple"), "--no-msa",
            "--sf-model", "custom", "--sampler", "reference", "--offload-plm"]
    for command in (["infer", "-q", "query.fa", "-t", "target.fa", "-o", "single"],
                    ["bench", "-i", "pairs.tsv", "-o", "batch"]):
        result = run_cli(tmp_path, *command, *args)
        assert result.returncode == 0, result.stdout + result.stderr
    a, b = [json.loads(line) for line in (tmp_path / "gpu.jsonl").read_text().splitlines()]
    assert a["complete"] and b["complete"] and a["shapes"] == b["shapes"]
    model, version, options, count = a["shapes"][0]["models"][0]
    assert model == "custom" and version and count == 1
    assert options == {"sampler": "reference", "offload_plm": True}


def test_run_device_isolation_batches_and_resume(tmp_path, two_gpus):
    args = (*pair_args(tmp_path), "--model", "boltz-2", "--seed", "2", "4", "6", "8",
            "--weights-dir", str(tmp_path / "weights"))
    marker = tmp_path / "weights" / (config.MODELS["boltz-2"].weight_files[0] + ".raw/done")
    marker.parent.mkdir(parents=True)
    marker.touch()
    group_backend(tmp_path, "cf-af3")
    binary = tmp_path / "cf-af3"
    # Neither native batch may finish until the other subprocess starts.
    probe = '''
import os, time
mask = os.environ["CUDA_VISIBLE_DEVICES"]
assert mask in ("3", "5")
(here / ("started-" + mask)).touch()
deadline = time.monotonic() + 8
while len(list(here.glob("started-*"))) < 2:
    assert time.monotonic() < deadline, "no parallel native batch"
    time.sleep(0.02)
'''
    binary.write_text(binary.read_text().replace("args = dict", probe + "\nargs = dict"))
    first = run_cli(tmp_path, *args, "--devices", "1,0", "--gpu-profile", "gpu.jsonl")
    assert first.returncode == 0, first.stdout + first.stderr
    assert sorted(calls(tmp_path)) == [["cf-af3", ["2,4"]], ["cf-af3", ["6,8"]]]
    history = [json.loads(line) for line in (tmp_path / "gpu.jsonl").read_text().splitlines()]
    assert len(history) == 2 and all(r["complete"] and r["seconds"] > 0 for r in history)
    resumed = run_cli(tmp_path, *args)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert len(calls(tmp_path)) == 2
    assert all(r["inference"] == "reused" for r in read_table(tmp_path / "out/tasks.tsv"))


def test_history_uses_only_completed_work_and_prefers_fitting_gpu(tmp_path, monkeypatch):
    groups = [("5",), ("3",)]
    large = dict(tokens=2048, msa_log2=8, models=["boltz2"])
    small = dict(tokens=64, msa_log2=1, models=["boltz2"])
    path = tmp_path / "history"
    path.write_text(json.dumps(dict(complete=True, devices=["GPU-A"], shapes=[large],
                                    seconds=6, sampled_peak_mib={"GPU-A": 14000})) + "\n")
    monkeypatch.setattr(gpu_profile, "inventory", lambda _: ({"5": "GPU-A", "3": "GPU-B"},
                                                              {"GPU-A": 32000, "GPU-B": 8000}))
    history = gpu_profile.GPUHistory(path, groups, ["5", "3"])
    keys = [json.dumps(x, sort_keys=True) for x in (small, large)]
    assert history.choose(groups[::-1], keys) == (1, ("5",))
    assert history.choose(groups[::-1], keys, ordered=True) == (0, ("3",))
    assert history.choose([("3",)], keys[::-1], ordered=True) == (1, ("3",))
    assert history.choose([("3",)], keys) == (0, ("3",))
    assert history.choose([("3",)], keys[1:]) is None
    history.measure(("3",), keys[:1], lambda: 1, lambda rc: rc == 0)
    assert not json.loads(path.read_text().splitlines()[-1])["complete"]


def test_sharded_call_checks_help_and_records_width(tmp_path, two_gpus):
    args = (*pair_args(tmp_path), "--model", "boltz-2", "--devices", "1,0", "--gpus-per-fold", "2",
            "--weights-dir", str(tmp_path / "weights"), "--seed", "7", "9")
    group_backend(tmp_path, "cf-af3")
    old = run_cli(tmp_path, *args)
    assert old.returncode and "does not advertise" in old.stderr and not (tmp_path / "out").exists()
    binary = tmp_path / "cf-af3"
    binary.write_text(binary.read_text().replace("--batch=<file>", "--gpus=N --batch=<file>").replace(
        'jobs = []', 'import os\nassert os.environ["CUDA_VISIBLE_DEVICES"] == "3,5"\n'
        'assert args["--gpus"] == "2" and "--batch" not in args\njobs = []'))
    run = run_cli(tmp_path, *args)
    assert run.returncode == 0, run.stdout + run.stderr
    assert calls(tmp_path) == [["cf-af3", ["7"]], ["cf-af3", ["9"]]]
    records = list((tmp_path / "out/infer").glob("*/prediction.json"))
    assert len(records) == 2 and all(json.loads(p.read_text())["parameters"]["gpus"] == 2 for p in records)


def test_dispatch_cancels_other_backend_process(tmp_path):
    running = tmp_path / "running"
    def execute(item, devices, cancelled):
        if item == "wait":
            script = f"import os,time; open({str(running)!r},'w').write(str(os.getpid())); time.sleep(30)"
            return gpu_schedule.gpu_run([sys.executable, "-c", script], devices, cancelled)
        deadline = time.monotonic() + 5
        while not running.exists():
            assert time.monotonic() < deadline
            time.sleep(0.01)
        raise RuntimeError("worker failed")
    with pytest.raises(RuntimeError, match="worker failed"):
        list(gpu_schedule.dispatch([("0",), ("1",)], ["wait", "fail"], execute))
    with pytest.raises(ProcessLookupError):
        os.kill(int(running.read_text()), 0)


@pytest.mark.parametrize("lanes,limit", [(1, 1), (2, 1), (2, 3)])
def test_dispatch_shortest_ready_cases_first_on_each_gpu(tmp_path, lanes, limit):
    groups = tuple((str(i),) for i in range(lanes))
    args = SimpleNamespace(score_workers=1, device_groups=groups, batch_size=limit)
    refs = {Path(str(i)): SimpleNamespace(sequences=("G", "A" * n))
            for i, n in enumerate((9, 2, 8, 6, 4, 5, 1, 3, 7))}
    rows = {p: [dict(status="pending")] for p in refs}
    assigned = {group: [] for group in groups}
    started = Barrier(lanes, timeout=5)

    def predict(root, ready, *unused, devices, **kwargs):
        if not assigned[devices]:
            started.wait()
        assigned[devices].extend(len(ref.sequences[1]) for ref in ready.values())

    case_pipeline.run_cases(tmp_path, refs, rows, list(bench.predictions(["af2"], None)), args,
                            None, None, prepare=None, predict_cases=predict)
    assert sorted(n for lane in assigned.values() for n in lane) == list(range(1, 10))
    for lane in assigned.values():
        assert lane == sorted(lane)
    if lanes > 1:
        assert sorted(n for lane in assigned.values() for n in lane[:limit]) == list(range(1, lanes * limit + 1))


@pytest.mark.parametrize("profile", [False, True])
def test_bench_exclusive_cases(tmp_path, monkeypatch, profile):
    refs = {Path(f"{i}.pdb"): SimpleNamespace(sequences=("G", "G")) for i in range(7)}
    args = SimpleNamespace(score_workers=1, batch_size=3, device_groups=(("3",), ("5",)), gpus_per_fold=1,
                           gpu_profile=tmp_path / "history" if profile else None, cuda_dir=None, weights_dir=None)
    monkeypatch.setattr(infer_cuda, "find_binary", lambda *args: Path(sys.executable))
    monkeypatch.setattr(gpu_schedule, "visible_devices", lambda: ["3", "5"])
    monkeypatch.setattr(gpu_profile, "inventory", lambda _: ({"3": "GPU-A", "5": "GPU-B"}, {}))
    rows = {p: [dict(status="pending")] for p in refs}
    together = Barrier(2, timeout=5)
    started = set()
    seen = []

    def prepare(root, refs, args, accept):
        a3m = root / "all.a3m"
        a3m.write_text(">q\nG\n")
        accept([a3m])
        return ""

    def predict(root, ready, *args, devices, on_ready, **kwargs):
        if devices not in started:
            started.add(devices)
            together.wait()
        assert len(ready) <= 3
        seen.extend(ready)
        for p in ready:
            rows[p][0].update(status="predicted", inference="individual")
            on_ready(p)

    def score(root, path, ref, entries, binary, *args):
        assert binary == "DockQ"
        return [path]

    monkeypatch.setattr(bench, "prepare_msa", prepare)
    monkeypatch.setattr(bench, "run_predictions", predict)
    monkeypatch.setattr(bench, "score_case", score)
    details = []
    bench.run_pipeline(tmp_path, refs, rows, list(bench.predictions(["af2"], [0])), args, "DockQ", details)
    assert sorted(seen) == sorted(refs)
    assert details == list(refs)
    if profile:
        assert all(json.loads(line)["complete"] for line in args.gpu_profile.read_text().splitlines())


@pytest.mark.parametrize("missing", [False, True])
def test_screen_global_top_k_across_shards(tmp_path, monkeypatch, missing):
    monkeypatch.setattr(screen.sf, "offload_replica_limit", lambda checkpoints: 2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,3")
    monkeypatch.setattr(gpu_schedule, "cuda_device_count", lambda: 2)
    interpreter = tmp_path / "apple-python"
    from test_pair_batch import script_cif
    make_runner(interpreter, script_cif() + '''
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
if "prepare" in args:
    Path(args[-1]).write_text(json.dumps(["/structure", "/confidence"]))
    sys.exit(0)
def arg(name):
    return args[args.index(name) + 1]
assert arg("--model") == "/structure" and arg("--confidence-model") == "/confidence"
out = Path(arg("--out"))
(out / "device").write_text(os.environ["CUDA_VISIBLE_DEVICES"])
for name, pair in json.loads(Path(arg("--input")).read_text())["queries"].items():
    seed = out / name / "seed_42"
    seed.mkdir(parents=True)
    (seed / (name + "_seed_42_sample_0.cif")).write_text(fake_cif(pair["chains"]))
    if "SKIP_SCORE" in os.environ and name.endswith("1"):
        continue
    (seed / (name + "_seed_42_confidences.json")).write_text(json.dumps({"iptm": int(name[-1]) / 5}))
''')
    root = tmp_path / "out"
    q, t = tmp_path / "q.fa", tmp_path / "t.fa"
    q.write_text(">q\nG\n")
    t.write_text(">a\nGG\n>b\nAAAAA\n>c\nAAA\n>d\nGGA\n")
    args = ["-q", str(q), "-t", str(t), "-o", str(root), "--top-k", "2", "--devices", "1,0",
            "--simplefold2-python", str(interpreter), "--af-model", "af2", "--no-msa"]
    launched = []
    def run(root, pairs, jobs, args, *, selected, prepared_alignments):
        assert prepared_alignments is None
        assert selected and jobs[0].model == "af2"
        launched.extend(pairs)
        return 0
    monkeypatch.setattr(screen, "run_pairs", run)
    if missing:
        monkeypatch.setenv("SKIP_SCORE", "1")
        with pytest.raises(SystemExit):
            screen.main(args)
        assert not launched
    else:
        assert screen.main(args) == 0
        assert len(launched) == 2
    shards = list((root / "simplefold2").glob("shard_*"))
    assert sorted((p / "device").read_text() for p in shards) == ["3", "5"]
    for shard in shards:
        queries = json.loads((shard / "queries.json").read_text())["queries"]
        lengths = [sum(len(c["sequence"]) for c in q["chains"]) for q in queries.values()]
        assert lengths == sorted(lengths)
    rows = read_table(root / "screen.tsv")
    assert [r["target"] for r in rows if r["selected"] == "1"] == ([] if missing else ["d", "c"])
    assert len(rows) == 4


def test_short_batch_splits_seeds_under_one_case_lock(tmp_path, two_gpus, monkeypatch):
    monkeypatch.setenv("STRUCTPPI_PROGRESS", "1")
    args = (*pair_args(tmp_path), "--model", "boltz-2", "--seed", "2", "4", "--devices", "1,0",
            "--weights-dir", str(tmp_path / "weights"), "--gpu-profile", "history.jsonl")
    (tmp_path / "target.fa").write_text(">t1\nG\n>alias\nG\n")
    group_backend(tmp_path, "cf-af3")
    marker = tmp_path / "weights" / (config.MODELS["boltz-2"].weight_files[0] + ".raw/done")
    marker.parent.mkdir(parents=True)
    marker.touch()
    result = run_cli(tmp_path, *args)
    assert result.returncode == 0, result.stdout + result.stderr
    assert sorted(calls(tmp_path)) == [["cf-af3", ["2"]], ["cf-af3", ["4"]]]
    assert "2/2" in result.stderr
    assert all(r["status"] == "ok" for r in read_table(tmp_path / "out/pair_tasks.tsv"))
    assert len((tmp_path / "history.jsonl").read_text().splitlines()) == 2
