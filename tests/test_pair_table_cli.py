"""Public pair-table contract, reusable crop outputs, and sparse prediction plans."""

import json

import pytest

from scripts.msa_cache import find_cached_alignments
from scripts.trim_disorder import crop_workers
from test_infer_cuda import FAKE_CUDA, make_runner, read_table, run_cli, setup_disopred


@pytest.mark.parametrize("command", [("run",), ("infer",), ("screen",), ("screen", "--contacts"),
                                     ("bench", "pairs"), ("trim",)])
def test_prediction_entrypoints_require_a_table(tmp_path, command):
    (tmp_path / "p.tsv").write_text("G G\n")
    (tmp_path / "p.fa").write_text(">p\nG\n")
    flags = ["-o", "out"]
    if command[0] in ("run", "infer"):
        flags += ["--model", "af2"]
    for source in (["-q", "p.fa", "-t", "p.fa"], ["-i", "p.tsv", "--fasta", "p.fa"]):
        run = run_cli(tmp_path, *command, *flags, *source)
        assert run.returncode == 2 and not (tmp_path / "out").exists()
    help_text = run_cli(tmp_path, *command, "--help").stdout
    assert "--input" in help_text and "--query" not in help_text and "--fasta" not in help_text


def test_worker_defaults_and_override(monkeypatch):
    from scripts import crop_tools
    monkeypatch.setattr(crop_tools, "available_cpus", lambda: 32)
    assert crop_workers(None, 100) == 16
    assert crop_workers(4, 100) == 4
    assert crop_workers(None, 2) == 2
    monkeypatch.setattr(crop_tools, "available_cpus", lambda: 1)
    assert crop_workers(None, 100) == 1


def test_unlabelled_bench_and_sparse_batch_inference(tmp_path):
    (tmp_path / "p.tsv").write_text("protein1\tprotein2\nG\tG\nG\tG\n")
    make_runner(tmp_path / "cf-af2", FAKE_CUDA)
    flags = ("-i", "p.tsv", "--no-msa", "--model", "af2", "--cuda-dir", ".")
    run = run_cli(tmp_path, "bench", "pairs", *flags, "-o", "scored")
    assert run.returncode == 0, run.stderr
    scores = read_table(tmp_path / "scored/bench.tsv")
    assert len(scores) == 2 and scores[0] == scores[1] and "label" not in scores[0]
    run = run_cli(tmp_path, "infer", *flags, "-o", "structures")
    assert run.returncode == 0, run.stderr
    root = tmp_path / "structures"
    task, = read_table(root / "pair_tasks.tsv")
    assert (root / task["prediction"]).is_file() and not (root / "msa").exists()
    assert not list(root.rglob("score"))
    assert len(read_table(root / "pairs.tsv")) == 2
    (tmp_path / "sparse.tsv").write_text("G A 0\nC G 1\nG A 1\nA G 0\n")
    preview = run_cli(tmp_path, "run", "-i", "sparse.tsv", "--model", "af2m", "--dry-run")
    assert preview.returncode == 0 and "4 pairs, 3 unique" in preview.stdout and "3 predictions" in preview.stdout


def test_trim_table_failures_mapping_conflicts_and_cross_run_cache(tmp_path, monkeypatch):
    tools = setup_disopred(tmp_path, monkeypatch)
    log = tmp_path / "calls"
    program = tools / "bin/diso_neighb"
    program.write_text(program.read_text() + f"\nwith open({str(log)!r}, 'a') as out: print(1, file=out)\n")
    a, b, c = (letter * 7 + "G" + letter * 7 for letter in "ACD")
    for seq in (a, b):
        p = tmp_path / "msa" / seq[0] / "0.a3m"
        p.parent.mkdir(parents=True)
        p.write_text(f">query\n{seq}\n>hit\n{seq.replace('G', seq[0])}\n")
    table = tmp_path / "p.tsv"
    table.write_text(f"protein1\tprotein2\tlabel\n{a}\t{b}\t1\n{c}\t{a}\t0\n{b}\t{a}\t0\n{a}\t{b}\t1\n")
    args = ("-i", "p.tsv", "--msa-dir", "msa")
    result = run_cli(tmp_path, "trim", *args, "-o", "out")
    root = tmp_path / "out"
    assert result.returncode == 1 and "3/4 rows" in result.stdout and "different A3Ms" in result.stderr
    assert [r["label"] for r in read_table(root / "pairs.tsv")] == ["1", "0", "1"]
    mapping = read_table(root / "mapping.tsv")
    assert [r["output_row"] for r in mapping] == ["1", "", "2", "3"]
    assert "missing MSA" in mapping[1]["reason"] and mapping[2]["msa_conflict"] == "protein1"
    assert mapping[0]["start1"] == mapping[0]["end1"] == "8"
    msa = find_cached_alignments(root / "msa_db", ["G"])
    assert msa["G"].read_text().splitlines() == [">query", "G", ">hit", "A"]
    assert len(log.read_text().splitlines()) == 2
    table.write_text(f"{b}\t{a}\n")
    assert run_cli(tmp_path, "trim", *args, "-o", "out").returncode == 1
    second = run_cli(tmp_path, "trim", *args, "-o", "other")
    assert second.returncode == 0 and "2 persistent cache hits" in second.stdout
    assert (tmp_path / "other/pairs.tsv").read_text() == "protein1\tprotein2\nG\tG\n"
    make_runner(tmp_path / "cf-af2", FAKE_CUDA + '\nassert "--a3m" not in flags\n')
    prediction = run_cli(tmp_path, "bench", "pairs", *args, "--model", "af2", "--no-msa", "--crop",
                         "--cuda-dir", ".", "-o", "bench")
    assert prediction.returncode == 0, prediction.stderr
    assert "2 persistent cache hits" in (tmp_path / "bench/bench.log").read_text()
    assert "--cpu 4" in (tmp_path / "bench/msa.log").read_text()
    assert len(log.read_text().splitlines()) == 2
    metadata = json.loads(next((tmp_path / "bench").rglob("prediction.json")).read_text())
    assert metadata["alignments"] == [] and metadata["trim"]["original_residues"]["target"] == [8, 8]
    standalone = run_cli(tmp_path, "infer", *args, "--model", "af2", "--no-msa", "--crop",
                         "--cuda-dir", ".", "-o", "single")
    assert standalone.returncode == 0, standalone.stdout + standalone.stderr
    assert (tmp_path / "single/af2/fold.cif").is_file()
    assert len(log.read_text().splitlines()) == 2
    archives = list((tmp_path / "crop-cache").rglob("*.zip"))
    assert len(archives) == 2
    archives[0].write_bytes(b"damaged")
    assert run_cli(tmp_path, "trim", *args, "-o", "repaired").returncode == 0
    assert len(log.read_text().splitlines()) == 3
    (tmp_path / "msa/A/0.a3m").write_text(f">query\n{a}\n>other\n{'A' * len(a)}\n")
    assert run_cli(tmp_path, "trim", *args, "-o", "changed").returncode == 0
    assert len(log.read_text().splitlines()) == 4


def test_sparse_pair_lookup_does_not_create_cross_products(tmp_path):
    from scripts.bench_pairs import screen_lookup
    from scripts.pair_batch import record_plan
    from scripts.pair_inputs import prediction_columns, prediction_rows
    from scripts.screen_evaluation import label_map
    from scripts.utils import sha256_str

    source = tmp_path / "listed.tsv"
    source.write_text("G A 1\nA G 0\nG A 1\n")
    queries, targets, _ = prediction_columns(prediction_rows(source))
    record_plan(tmp_path, queries, targets, {"mode": "screen", "pairing": "rows"})
    plan = json.loads((tmp_path / "pair_plan.json").read_text())
    assert label_map(source, plan, None) == {"pair_000000001": 1, "pair_000000002": 0}
    lookup = screen_lookup(tmp_path, plan)
    g, a = map(sha256_str, ("G", "A"))
    assert lookup((g, a)).name == "pair_000000001"
    assert lookup((a, g)).name == "pair_000000002"
    assert lookup((a, a)) is None
    source.write_text("G G 1\n")
    with pytest.raises(ValueError, match="pair not found"):
        label_map(source, plan, None)
