"""Exercise the contact-only server protocol and the published query × target matrices."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import config, environment, prediction_io, screen
from test_infer_cuda import make_runner, read_table, run_cli, setup_disopred


# The wheel dispatches the featuriser by argv[0]. No real weights or CUDA are needed.
FETCH = r'''
import sys
from pathlib import Path
if sys.argv[0].endswith("-featurise"):
    flags = dict(arg.split("=", 1) for arg in sys.argv[2:] if "=" in arg)
    if "--a3m" in flags:
        assert flags["--family"] == "protenix_mini"
        assert all(Path(p).is_file() for p in flags["--a3m"].split(","))
    folder = Path(sys.argv[1])
    folder.mkdir()
    (folder / "chains").write_text(flags["--sequence"])
else:
    key = sys.argv[-1]
    root = Path(sys.argv[1].split("=", 1)[1])
    for name in ([key, "esmc"] if key.startswith("ef2") else [key]):
        (root / name).mkdir(parents=True, exist_ok=True)
        print(key + ":", root / name)
'''


SERVER = r'''
import json, os, sys, time
from pathlib import Path
if sys.argv[1:] == ["--structppi-contact-version"]:
    print("structppi-contacts-v1")
    sys.exit(0)
assert sys.argv[1] == "-" and "--contacts-only" in sys.argv
import numpy as np
binary = Path(sys.argv[0])
startup = dict(arg.split("=", 1) for arg in sys.argv[2:] if "=" in arg)
job = Path(startup["--serve"]) / "fold.job"
af3 = binary.name == "cf-af3"
assert startup.get("--family") == "protenix_mini" if af3 else startup["--fold-bundle"].endswith("ef2.1-fast")
deadline = time.monotonic() + 20
while time.monotonic() < deadline:
    if not job.is_file():
        time.sleep(.002)
        continue
    folder, *options = job.read_text().splitlines()
    job.unlink()
    if folder == "quit":
        sys.exit(0)
    flags = dict(opt.split("=", 1) for opt in options)
    out = Path(flags.pop("--out"))
    seed = flags.pop("--seeds" if af3 else "--seed")
    assert flags == ({"--recycles": "3"} if af3 else {"--passes": "4"})
    assert out.name == "contacts.npy"
    sequence = (Path(folder) / "chains").read_text()
    size = len(sequence) - 1
    with (binary.parent / "calls").open("a") as f:
        print(json.dumps([binary.name, os.getpid(), sequence, int(seed)]), file=f)
    # An asymmetric fixture exposes a swapped block or an accidental average.
    matrix = np.arange(size ** 2, dtype=np.float32).reshape(size, size) / size ** 2
    rows = sequence.index(":")
    block = matrix[:rows, rows:]
    if (binary.parent / "vary-seeds").exists():
        block = block * (int(seed) / 10)
    if af3 and (binary.parent / "bad-map").exists():
        block[0, 0] = np.nan
    np.save(out, block if af3 else 1 - block)
    job.with_suffix(".tmp").write_text("0")
    job.with_suffix(".tmp").replace(job.with_suffix(".done"))
sys.exit(9)
'''


@pytest.fixture
def contact_backend(tmp_path):
    make_runner(tmp_path / "cf-fetch", FETCH)
    for name in ("cf-af3", "cf-ef2"):
        make_runner(tmp_path / name, SERVER)
    return ("--weights-dir", "weights", "--cuda-dir", ".")


@pytest.fixture
def contact_run(tmp_path, contact_backend):
    (tmp_path / "q.fa").write_text(">query\nGA\n")
    (tmp_path / "t.fa").write_text(">long\nAGG\n>short\nA\n>dup\nAGG\n")
    return ("screen", "--contacts", "-q", "q.fa", "-t", "t.fa", "-o", "out", *contact_backend)


def calls(root):
    return [json.loads(line) for line in (root / "calls").read_text().splitlines()]


def test_both_contact_models_order_axes_alias_reuse_and_repair(tmp_path, contact_run):
    out = tmp_path / "out"
    run = run_cli(tmp_path, *contact_run)
    assert not run.returncode, run.stderr + run.stdout
    rows = read_table(out / "screen.tsv")
    assert len(rows) == 6 and "iptm" not in rows[0] and "structure" not in rows[0]
    assert [r["target"] for r in rows] == ["long", "long", "short", "short", "dup", "dup"]
    assert [r["model"] for r in rows] == list(config.CONTACT_MODELS) * 3
    assert all(r["inference"] == "alias" for r in rows[-2:])
    assert [r["contact_map"] for r in rows[-2:]] == [r["contact_map"] for r in rows[:2]]
    assert not list(out.rglob("*.pdb")) and not list(out.rglob("*.cif"))
    assert not list(out.rglob("*confidences.json")) and not (out / "msa").exists()
    before = calls(tmp_path)
    assert len(before) == 4
    for binary, seed in (("cf-af3", 42), ("cf-ef2", 0)):
        group = [call for call in before if call[0] == binary]
        assert [c[2:] for c in group] == [["GA:A", seed], ["GA:AGG", seed]]
        assert len({c[1] for c in group}) == 1
    for row in rows:
        path = out / row["contact_map"]
        n = 2 + int(row["target_length"])
        expected = np.arange(n * n, dtype=np.float32).reshape(n, n)[:2, 2:] / n ** 2
        if row["model"] == "esmfold2.1-fast":
            expected = 1 - expected
        np.testing.assert_array_equal(np.load(path, allow_pickle=False), expected)
        meta = json.loads(path.with_name("prediction.json").read_text())
        assert meta["output_format"] == "contacts" and set(meta["artifacts"]) == {path.name}
        assert not {"steps", "samples"}.intersection(meta["parameters"])
    assert run_cli(tmp_path, *contact_run).returncode == 0 and calls(tmp_path) == before
    (out / rows[1]["contact_map"]).write_bytes(b"corrupt")
    assert run_cli(tmp_path, *contact_run).returncode == 0
    assert len(calls(tmp_path)) == 5 and calls(tmp_path)[-1][0] == "cf-ef2"
    assert json.loads((out / "screen_metrics.json").read_text())["reused"] == 3
    evaluation = run_cli(tmp_path, "bench", "screen", "-i", "out", "--labels", "out/pairs.tsv")
    assert evaluation.returncode and "no ipTM ranking" in evaluation.stderr


@pytest.mark.parametrize("model", ["ptxm", "esmfoldv2.1-fast"])
def test_contact_single_model_and_explicit_seed(tmp_path, contact_run, model):
    args = (*contact_run, "--model", model, "--seed", "7")
    if model == "ptxm":
        for seq in ("GA", "AGG", "A"):
            folder = tmp_path / "cache" / seq
            folder.mkdir(parents=True)
            (folder / "0.a3m").write_text(f">seq\n{seq}\n")
        args += ("--msa-dir", "cache", "--msa-offline")
    run = run_cli(tmp_path, *args)
    assert run.returncode == 0, run.stderr + run.stdout
    assert len(calls(tmp_path)) == 2 and {c[3] for c in calls(tmp_path)} == {7}
    assert {r["model"] for r in read_table(tmp_path / "out/screen.tsv")} == {config.model_name(model)}
    assert (tmp_path / "out/msa").exists() == (model == "ptxm")
    assert run_cli(tmp_path, *contact_run).returncode == 1  # Never mix different plans.


@pytest.mark.parametrize("flags", [("--top-k", "1"), ("--refine-model", "af2"), ("--model", "af2"),
                                   ("--backend", "python"), ("--gpus-per-fold", "2")])
def test_contacts_reject_structure_paths_before_preparation(contact_run, flags):
    with pytest.raises(SystemExit) as exc:
        screen.parse_args(screen.screen_parser(), [*contact_run[1:], *flags])
    assert exc.value.code == 2


def test_unsupported_server_never_falls_back_to_structure_generation(tmp_path, contact_run):
    make_runner(tmp_path / "cf-ef2", "print('unsupported')")
    run = run_cli(tmp_path, *contact_run)
    assert run.returncode and "lacks contact-only CUDA" in run.stderr
    assert not (tmp_path / "calls").exists()


@pytest.mark.parametrize("value", [np.nan, np.inf, -1., 1.1, "shape", "dtype", "structure", "empty"])
def test_invalid_contact_output_cannot_be_published(tmp_path, value):
    result, target = tmp_path / "result", tmp_path / "published"
    result.mkdir()
    matrix = np.zeros((1, 2), dtype=np.float32)
    if value == "shape":
        matrix = matrix.T
    elif value == "dtype":
        matrix = matrix.astype(np.float64)
    elif value == "structure":
        (result / "fold.pdb").touch()
    elif value != "empty":
        matrix[0, 1] = value
    path = result / config.CONTACT_FILENAME
    if value == "empty":
        path.touch()
    else:
        np.save(path, matrix)
    with pytest.raises(ValueError):
        prediction_io.publish_prediction(result, target, dict(model="protenix-mini", output_format="contacts"), ("G", "AG"))
    assert not target.exists()


def test_managed_contacts_install_once_and_keep_existing_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(tmp_path))
    monkeypatch.delenv(config.CUDA_DIR_ENV, raising=False)
    monkeypatch.setattr(environment, "cuda_build_compiler", lambda root: Path("nvcc"))
    monkeypatch.setattr(environment, "archive_cuda_source", lambda source, stage: None)
    commands = []
    monkeypatch.setattr(environment, "install_command", lambda cmd, **kw: commands.append(cmd))

    def compile_cuda(stage, nvcc, binaries):
        tool = stage / "cpp/featurise/featurise"
        tool.parent.mkdir(parents=True)
        make_runner(tool, FETCH)
        for name in ("fetch-weights", "af3-featurise", "ef2-featurise"):
            tool.with_name(name).symlink_to(tool.name)
        for name in binaries:
            make_runner(stage / name, SERVER)

    monkeypatch.setattr(environment, "compile_cuda", compile_cuda)
    original = environment.protenix_dir(tmp_path)
    original.mkdir(parents=True)
    directory = environment.contact_backend(None, config.CONTACT_MODELS)
    assert directory == environment.contact_backend(None, config.CONTACT_MODELS)
    assert original.is_dir() and directory != original
    assert [cmd[-1] for cmd in commands] == [environment.MINI_PATCH, environment.CONTACT_PATCH]


@pytest.mark.parametrize("embed", [True, False])
def test_offline_viewer_index_and_safe_fasta_names(tmp_path, monkeypatch, embed):
    from scripts import contact_maps
    from scripts.run_report import predictions
    from scripts.utils import file_sha256

    monkeypatch.setattr(contact_maps, "EMBED_LIMIT", 4096 if embed else 0)
    name = "pair_000000001"
    pair = (("query</script>", "GA"), ("target", "A"))
    jobs = list(predictions(config.CONTACT_MODELS, None))
    tasks = {Path(name): []}
    for job in jobs:
        path = tmp_path / "contacts" / name / "infer" / job.name / config.CONTACT_FILENAME
        path.parent.mkdir(parents=True)
        np.save(path, np.array([[.2], [.8]], dtype=np.float32))
        path.with_name(config.PREDICTION_FILENAME).write_text(json.dumps({"artifacts": {path.name: file_sha256(path)}}))
        tasks[Path(name)].append(dict(status="predicted", prediction=str(path.relative_to(tmp_path))))
    viewer = tmp_path / "contacts.html"
    contact_maps.write_report(tmp_path / "screen.tsv", viewer, {name: pair}, {"pair_000000002": (name, pair)}, tasks, jobs)
    html = viewer.read_text()
    assert "query</script>" not in html and "__CONTACT_INDEX__" not in html
    entry, = json.loads(html.split('id="index">')[1].split("</script>")[0])
    assert entry["query"] == "query</script>" and entry["height"] == 2 and entry["width"] == 1
    assert len(entry["maps"]) == 2
    for item in entry["maps"]:
        assert ("data" in item) == embed
        if not embed:
            assert item["sha256"] == file_sha256(tmp_path / item["path"])


def test_explicit_default_seed_reuses_the_same_map(tmp_path, contact_run):
    args = (*contact_run, "--model", "ef2.1-fast")
    assert run_cli(tmp_path, *args).returncode == 0
    assert run_cli(tmp_path, *args, "--seed", "0").returncode == 0
    assert len(calls(tmp_path)) == 2
    assert json.loads((tmp_path / "out/screen_metrics.json").read_text())["reused"] == 2


def test_bench_concat_scores_each_map_and_keeps_input_order(tmp_path, contact_backend):
    (tmp_path / "pairs.tsv").write_text("GA AGG 1\nGA A 0\nGA AGG 0\n")
    args = ("bench", "pairs", "--mode", "concat", "-i", "pairs.tsv", "-o", "scores.tsv", *contact_backend)
    run = run_cli(tmp_path, *args)
    assert run.returncode == 0, run.stderr + run.stdout
    root = tmp_path / "scores.work"
    summary = read_table(tmp_path / "scores.tsv")
    assert list(summary[0]) == ["protein1", "protein2", "label", "protenix-mini_score", "esmfold2.1-fast_score"]
    assert [(row["protein2"], row["label"]) for row in summary] == [("AGG", "1"), ("A", "0"), ("AGG", "0")]
    assert summary[0] == dict(summary[2], label="1")
    assert float(summary[0]["protenix-mini_score"]) == pytest.approx(9 / 25)
    assert float(summary[0]["esmfold2.1-fast_score"]) == pytest.approx(1 - 2 / 25)
    assert len(calls(tmp_path)) == 4
    assert [c[2] for c in calls(tmp_path)] == ["GA:A", "GA:AGG"] * 2
    tasks = read_table(root / "bench_tasks.tsv")
    assert len(tasks) == 4
    assert not {"iptm", "ipsae", "pae_cutoff", "dist_cutoff"}.intersection(tasks[0])
    for row in tasks:
        matrix = np.load(root / row["prediction"], allow_pickle=False)
        assert row["status"] == "ok" and row["stage"] == "score"
        assert float(row["score"]) == float(matrix.max())
        i = int(row["pair"].split("_")[1]) - 1
        assert float(summary[i][row["model"] + "_score"]) == float(matrix.max())
    assert not any(p.suffix in (".cif", ".pdb", ".mmcif") or "confidences" in p.name for p in root.rglob("*"))
    assert not (root / "msa").exists()
    assert run_cli(tmp_path, *args).returncode == 0 and len(calls(tmp_path)) == 4
    assert read_table(tmp_path / "scores.tsv") == summary
    assert {row["inference"] for row in read_table(root / "bench_tasks.tsv")} == {"reused"}
    changed = run_cli(tmp_path, "bench", "pairs", "--mode", "struct", "--no-msa", "-i", "pairs.tsv",
                      "-o", "scores.tsv", *contact_backend)
    assert changed.returncode == 1 and "settings changed" in changed.stderr
    assert read_table(tmp_path / "scores.tsv") == summary


def test_bench_concat_crop_uses_one_calculation_per_chain(tmp_path, contact_backend, monkeypatch):
    tools = setup_disopred(tmp_path, monkeypatch)
    program = tools / "bin/diso_neighb"
    program.write_text(program.read_text() + f"""
with open({str(tmp_path / "crop_calls")!r}, 'a') as handle:
    print('called', file=handle)
""")
    a, b, c = (letter * 7 + "G" + letter * 7 for letter in "ACD")
    for chain in (a, b, c):
        source = tmp_path / "cache" / chain[0] / "0.a3m"
        source.parent.mkdir(parents=True)
        source.write_text(f">query\n{chain}\n>hit\n{chain.replace('G', chain[0])}\n")
    (tmp_path / "pairs.tsv").write_text(f"{a} {b} 1\n{c} {a} 0\n{b} {a} 1\n")
    make_runner(tmp_path / "cf-fetch", FETCH.replace(
        'assert all(Path(p).is_file() for p in flags["--a3m"].split(","))',
        'assert all(Path(p).read_text().splitlines()[1] == "G" for p in flags["--a3m"].split(","))'))
    args = ("bench", "pairs", "--mode", "concat", "--model", "ptxm", "-i", "pairs.tsv", "-o", "out",
            "--crop", "--msa", "--msa-dir", "cache", "--msa-offline", "--msa-cpu", "2", *contact_backend)
    for _ in range(2):
        run = run_cli(tmp_path, *args)
        assert run.returncode == 0, run.stderr + run.stdout
        assert (tmp_path / "crop_calls").read_text().splitlines() == ["called"] * 3
        assert [call[2] for call in calls(tmp_path)] == ["G:G"] * 3
        assert [row["protein1"] for row in read_table(tmp_path / "out/bench.tsv")] == [a, c, b]
    assert {row["inference"] for row in read_table(tmp_path / "out/bench_tasks.tsv")} == {"reused"}


def test_bench_concat_median_of_seed_maxima_and_invalid_map(tmp_path, contact_backend):
    (tmp_path / "pairs.tsv").write_text("GA AGG 1\n")
    (tmp_path / "vary-seeds").touch()
    args = ("bench", "-i", "pairs.tsv", "--mode", "concat", "--model", "ptxm", "--seed", "1", "3", "8",
            "-o", "results", *contact_backend)
    run = run_cli(tmp_path, *args)
    assert run.returncode == 0, run.stderr + run.stdout
    tasks = read_table(tmp_path / "results/bench_tasks.tsv")
    assert [float(r["score"]) for r in tasks] == pytest.approx([.036, .108, .288])
    row, = read_table(tmp_path / "results/bench.tsv")
    assert float(row["protenix-mini_score"]) == float(tasks[1]["score"])
    broken = tmp_path / "results" / tasks[0]["prediction"]
    broken.write_bytes(b"corrupted")
    (tmp_path / "bad-map").touch()
    failed = run_cli(tmp_path, *args)
    assert failed.returncode == 1
    tasks = read_table(tmp_path / "results/bench_tasks.tsv")
    assert tasks[0]["status"] == "failed" and tasks[0]["score"] == ""
    assert [r["inference"] for r in tasks[1:]] == ["reused", "reused"]
    assert read_table(tmp_path / "results/bench.tsv")[0]["protenix-mini_score"] == ""


def test_bench_concat_reuses_screen_and_labelled_sources_by_sequence(tmp_path, contact_run, contact_backend):
    (tmp_path / "q.fa").write_text(">unused\nA\n>query\nGA\n>same\nGA\n")
    assert run_cli(tmp_path, *contact_run).returncode == 0
    before = calls(tmp_path)
    (tmp_path / "seq.fa").write_text(">q\nGA\n>x\nA\n>y\nAGG\n")
    (tmp_path / "pairs.csv").write_text("q,x,1\nq,y,0\n")
    args = ("bench", "pairs", "--mode", "concat", "--model", "ef2.1-fast", "-i", "pairs.csv",
            "--fasta", "seq.fa", *contact_backend)
    run = run_cli(tmp_path, *args, "-o", "scores.tsv", "--reuse-from", "out/screen.tsv")
    assert run.returncode == 0, run.stderr + run.stdout
    rows = read_table(tmp_path / "scores.work/bench_tasks.tsv")
    assert all(r["inference"] == "reused" for r in rows)
    assert calls(tmp_path) == before
    assert [float(r["score"]) for r in rows] == pytest.approx([1 - 2 / 9, 1 - 2 / 25])
    (tmp_path / "pairs.csv").write_text("q,y,0\nq,x,1\n")
    again = run_cli(tmp_path, *args, "-o", "other", "--reuse-from", "scores.tsv")
    assert again.returncode == 0, again.stderr + again.stdout
    assert calls(tmp_path) == before
    assert read_table(tmp_path / "other/bench.tsv") == read_table(tmp_path / "scores.tsv")[::-1]
    copied = tmp_path / "other" / read_table(tmp_path / "other/bench_tasks.tsv")[0]["prediction"]
    original = tmp_path / "scores.work" / rows[1]["prediction"]
    assert copied.read_bytes() == original.read_bytes() and not copied.samefile(original)


@pytest.mark.parametrize("option", [("--model", "af2"), ("--backend", "python"), ("--gpus-per-fold", "2")])
def test_bench_concat_rejects_structure_backends_before_work(tmp_path, option):
    run = run_cli(tmp_path, "bench", "pairs", "--mode", "concat", "-i", "pairs.tsv", "-o", "out", *option)
    assert run.returncode == 2 and "--mode concat" in run.stderr
    assert not (tmp_path / "out").exists()
