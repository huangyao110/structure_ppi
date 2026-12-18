"""Drive the AF2 and AF3 resident protocols with tiny CPU-only executables."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import config, infer_cuda
from scripts.bench_batch import BatchCache, run_predictions
from scripts.run_report import predictions
from test_infer_cuda import FAKE_CUDA, make_inputs, make_runner, run_cli


TOOLS = r'''
import json, sys
from pathlib import Path
name = Path(sys.argv[0]).name
if not name.endswith("-featurise"):
    key = sys.argv[-1]
    bundle = Path(sys.argv[1].split("=", 1)[1]) / key
    bundle.mkdir(parents=True, exist_ok=True)
    print(key + ":", bundle)
else:
    flags = dict(arg.split("=", 1) for arg in sys.argv[2:] if "=" in arg)
    if name == "af2-featurise":
        assert Path(flags["--bundle"]).name in ("model_1_ptm", "model_1_multimer_v3")
        assert [flags["--recycles"], flags["--max-msa"], flags["--max-extra"]] == ["3", "512", "1024"]
        if flags["--seed"] == "99":
            sys.exit(5)
    else:
        assert "--no-weights" in sys.argv and "--seed" not in flags and "--seeds" not in flags
    for path in flags.get("--a3m", "").split(","):
        if path:
            assert Path(path).read_text() == ">a\nG\n"
    directory = Path(sys.argv[1])
    directory.mkdir()
    (directory / "input.json").write_text(json.dumps(flags))
'''


SERVER = r'''
import json, os, sys, time
from pathlib import Path
if "--help" in sys.argv:
    print("--seeds=LIST --batch=FILE")
    sys.exit(0)
binary = Path(sys.argv[0])
assert sys.argv[1] == "-" and "--fast" in sys.argv
startup = dict(arg.split("=", 1) for arg in sys.argv[2:] if "=" in arg)
key = Path(startup["--bundle"]).name
if binary.name == "cf-af3":
    assert key == startup["--family"] and "--fold" in sys.argv
def record(event, *values):
    with (binary.parent / "events").open("a") as log:
        print(json.dumps([event, key, os.getpid(), *values]), file=log)
record("start", os.getenv("CUDA_VISIBLE_DEVICES"))
path = Path(startup["--serve"]) / "fold.job"
deadline = time.monotonic() + 25
while time.monotonic() < deadline:
    if not path.is_file():
        time.sleep(.002)
        continue
    directory, *args = path.read_text().splitlines()
    path.unlink()
    if directory == "quit":
        record("quit")
        sys.exit(0)
    features = json.loads((Path(directory) / "input.json").read_text())
    options = dict(arg.split("=", 1) for arg in args)
    assert options.pop("--recycles") == ("9" if key == "protenix2" else "3")
    out = Path(options.pop("--out"))
    if binary.name == "cf-af2":
        assert features["--bundle"] == startup["--bundle"]
        assert not options
        seeds = [features["--seed"]]
    else:
        assert features["--family"] == key
        seeds = options.pop("--seeds").split(",")
        if key in ("protenix2", "protenix_mini"):
            assert len(seeds) == 1
            assert options == {"--steps": "5" if key == "protenix_mini" else "200", "--samples": "5"}
        else:
            assert options == {"--steps": "200", "--samples": "1"}
    record("request", seeds, directory)
    if seeds == ["91"]:
        sys.exit(7)
    for seed in seeds:
        sample = out if len(seeds) == 1 else out.with_name(f"fold_seed{seed}_sample0.cif")
        sys.argv = [str(binary), "--model=" + key, "--sequence=" + features["--sequence"],
                    "--out=" + str(sample), "--seed=" + seed]
        exec(FAKE_CUDA, {})
        if len(seeds) > 1 and seed == "92":
            sample.with_name(sample.stem + "_confidences.json").write_text("{}")
    path.with_suffix(".tmp").write_text("0")
    path.with_suffix(".tmp").replace(path.with_suffix(".done"))
sys.exit(8)
'''


def install(root, wheel=False):
    if wheel:
        make_runner(root / "cf-fetch", TOOLS)
    else:
        tools = root / "cpp/featurise"
        tools.mkdir(parents=True)
        for name in ("fetch-weights", "af2-featurise", "af3-featurise"):
            make_runner(tools / name, TOOLS)
    for name in ("cf-af2", "cf-af3"):
        make_runner(root / name, f"FAKE_CUDA = {FAKE_CUDA!r}\n" + SERVER)


def events(root):
    return [json.loads(line) for line in (root / "events").read_text().splitlines()]


def test_next_wave_uses_warm_checkpoint_first_and_keeps_report_order(tmp_path):
    install(tmp_path)
    args = SimpleNamespace(cuda_dir=tmp_path, weights_dir=tmp_path / "weights", no_msa=True, batch_size=1)
    models = ["af2", "boltz-2"]
    jobs = list(predictions(models, [7]))
    cache = BatchCache()
    ready = []
    try:
        for path in (Path("first"), Path("second")):
            rows = {path: [dict(status="pending") for _ in jobs]}
            refs = {path: SimpleNamespace(sequences=("G", "G"))}
            run_predictions(tmp_path, refs, rows, jobs, {}, args, cache=cache, on_ready=ready.append)
            assert [Path(row["prediction"]).parent.name for row in rows[path]] == [job.name for job in jobs]
    finally:
        cache.close()
    assert ready == [Path("first"), Path("second")]
    a, b = (config.MODELS[m].checkpoint for m in models)
    calls = events(tmp_path)
    assert [key for event, key, *_ in calls if event == "start"] == [a, b, a]
    assert [key for event, key, *_ in calls if event == "request"] == [a, b, b, a]


@pytest.mark.parametrize("alias, checkpoint", [("ptx", "protenix2"), ("ptxm", "protenix_mini")])
def test_protenix_keeps_one_server_and_ranks_each_seed(tmp_path, alias, checkpoint):
    install(tmp_path)
    model = config.model_name(alias)
    if alias == "ptx":
        assert config.model_name("ptx2.0") == model
    assert config.MODELS[model].supports_msa
    assert config.MODELS[model].checkpoint == checkpoint
    msa = tmp_path / "cache" / "entry" / "0.a3m"
    msa.parent.mkdir(parents=True)
    msa.write_text(">a\nG\n")
    (tmp_path / "pairs.tsv").write_text("G G 1\n")
    args = ("bench", "pairs", "-i", "pairs.tsv", "-o", "out", "--model", alias,
            "--cuda-dir", ".", "--weights-dir", "weights", "--msa-dir", "cache", "--msa-offline",
            "--seed", "7", "9", "--seed-batch-size", "8")
    result = run_cli(tmp_path, *args)
    assert not result.returncode, result.stderr + result.stdout
    rows = events(tmp_path)
    assert [row[0] for row in rows] == ["start", "request", "request", "quit"]
    assert {row[1] for row in rows} == {checkpoint}
    assert len({row[2] for row in rows}) == 1
    assert [row[3] for row in rows[1:3]] == [["7"], ["9"]]
    assert rows[1][4] == rows[2][4]
    assert not run_cli(tmp_path, *args).returncode
    assert events(tmp_path) == rows


@pytest.mark.parametrize("wheel", [False, True])
def test_infer_switches_checkpoints_and_groups_only_seeds(tmp_path, wheel):
    install(tmp_path, wheel)
    make_inputs(tmp_path)
    models = ["af2", "af2m", "boltz-2", "mol-1", "opendde-v2"]
    args = ("infer", "-q", "query.fa", "-t", "target.fa", "--no-msa", "--output", "out",
            "--cuda-dir", ".", "--weights-dir", "weights", "--model", *models,
            "--seed", "7", "9", "13", "--seed-batch-size", "2")
    result = run_cli(tmp_path, *args)
    assert not result.returncode, result.stderr + result.stdout
    calls = events(tmp_path)
    assert [(e, k) for e, k, *_ in calls if e != "request"] == [
        (event, config.MODELS[m].checkpoint) for m in models for event in ("start", "quit")]
    for model in models:
        subset = [row for row in calls if row[1] == config.MODELS[model].checkpoint]
        assert len({row[2] for row in subset}) == 1
        assert [row[3] for row in subset if row[0] == "request"] == (
            [["7"], ["9"], ["13"]] if model in ("af2", "af2m") else [["7", "9"], ["13"]])
        for seed in (7, 9, 13):
            directory = tmp_path / "out" / f"{model}_seed-{seed}"
            summary = json.loads((directory / config.CONFIDENCE_SUMMARY_FILENAME).read_text())
            assert summary["arguments"]["--seed"] == str(seed)
            assert summary["checkpoint"] == config.MODELS[model].checkpoint


@pytest.mark.parametrize("model,seeds", [("af2", [1, 99]), ("boltz-2", [1, 92, 3])])
def test_preserve_completed_siblings_and_release_locks(tmp_path, model, seeds):
    install(tmp_path)
    devices = ("7",)
    args = SimpleNamespace(cuda_dir=tmp_path, weights_dir=tmp_path / "weights", batch_size=1,
                           device_groups=(devices,), seed_batch_size=2)
    a3m = tmp_path / "input.a3m"
    a3m.write_text(">a\nG\n")
    cache = BatchCache()

    def run(name, planned):
        path = Path(name)
        jobs = list(predictions([model], planned))
        rows = {path: [dict(status="pending") for _ in jobs]}
        refs = {path: SimpleNamespace(sequences=("G", "G"))}
        run_predictions(tmp_path, refs, rows, jobs, {"G": a3m}, args, cache=cache, devices=devices)
        return rows[path]

    try:
        first = run("one", seeds)
        second = run("two", [5])
        assert first[0]["inference"] == second[0]["inference"] == "resident"
        if model == "af2":
            assert "exit code 5" in first[1]["reason"]
        else:
            assert all(row["status"] == "predicted" for row in first)
        assert run("two", [5])[0]["inference"] == "reused"
    finally:
        cache.close()
    calls = events(tmp_path)
    assert len({row[2] for row in calls}) == 1 and calls[0][3] == "7" and calls[-1][0] == "quit"
    requests = [row for row in calls if row[0] == "request"]
    if model == "boltz-2":
        assert [r[3] for r in requests] == [["1", "92"], ["3"], ["92"], ["5"]]
        assert len({r[4] for r in requests[:3]}) == 1
    assert not list(tmp_path.rglob(".colabfold-*"))


def test_server_crash_only_fails_active_seed_and_sharding_uses_standalone(tmp_path):
    install(tmp_path)
    make_inputs(tmp_path)
    runner = infer_cuda.CudaRunner("boltz-2", tmp_path / "cf-af3", tmp_path / "weights")
    assert runner.resident_worker(("1", "2")) is None
    result = run_cli(tmp_path, "infer", "-q", "query.fa", "-t", "target.fa", "--no-msa", "-o", "out",
                     "--cuda-dir", ".", "--weights-dir", "weights", "--model", "boltz-2",
                     "--seed", "91", "23", "--seed-batch-size", "1")
    assert result.returncode == 1
    assert not (tmp_path / "out/boltz-2_seed-91").exists()
    assert (tmp_path / "out/boltz-2_seed-23/prediction.json").is_file()
    assert [e[0] for e in events(tmp_path)] == ["start", "request", "start", "request", "quit"]
