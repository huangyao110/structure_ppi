"""Exercise labelled pairs using synthetic predictions and the real interface scorer."""

import json

import pytest

from scripts import config
from scripts.bench_pairs import COMMON, read_pairs
from test_infer_cuda import FAKE_CUDA, make_runner, read_table, run_cli, serve_msa, setup_disopred
from test_pair_batch import script_cif


def apple_backend(root):
    make_runner(root / "apple", script_cif() + '''
import sys, json, numpy as np
from pathlib import Path
here = Path(sys.argv[0]).parent
if "prepare" in sys.argv:
    Path(sys.argv[-1]).write_text(json.dumps(["/model", "/confidence"]))
    sys.exit(0)
out = Path(sys.argv[sys.argv.index("--out")+1])
queries = json.loads(Path(sys.argv[sys.argv.index("--input")+1]).read_text())["queries"]
assert "--confidence" in sys.argv and "--write-pae" in sys.argv
seeds = sys.argv[sys.argv.index("--seeds")+1]
with (here / "requests").open("a") as log:
    print(seeds, *queries, file=log)
for name, pair in queries.items():
    chains = pair["chains"]
    assert all(len(c["sequence"]) == 1 for c in chains)
    paths = [c.get("main_msa_file_paths") for c in chains]
    mode = sys.argv[sys.argv.index("--msa-mode")+1]
    if mode == "provided":
        assert all(Path(p).read_text().splitlines()[1] == "G" for p in paths)
        if (here / "tools").exists():
            assert [Path(p).read_text().splitlines()[-1] for p in paths] == ["A", "C"]
    else:
        assert mode == "single" and not any(paths)
    for seed in seeds.split(","):
        prefix = out / name / ("seed_" + seed) / (name + "_seed_" + seed)
        prefix.parent.mkdir(parents=True)
        cif = fake_cif(chains).replace("Cartn_z", "Cartn_z\\n_atom_site.B_iso_or_equiv")
        cif = "\\n".join(line + " 90" if line.startswith("ATOM") else line for line in cif.splitlines())
        Path(str(prefix) + "_sample_0.cif").write_text(cif + "\\n")
        summary = {"iptm":0.6 if seed == "5" else 0.8, "ptm":0.5, "avg_plddt":90.0, "has_clash":False,
                   "gpde":2.2, "chain_pair_iptm":{"A":{"B":0.8},"B":{"A":0.8}}}
        Path(str(prefix) + "_confidences.json").write_text(json.dumps(summary))
        bad = seed == "5" and (here / "bad").exists()
        np.savez_compressed(str(prefix) + "_pae.npz", pae=[[0.,3.],[4.,0.]], token_res_ids=[1,1],
                            token_chain_ids=["B","A"] if bad else ["A","B"])
''')


@pytest.mark.parametrize("text,error", [
    ("G,G,2", "label"), ("G,G,0.0", "label"), ("G,G,1,x", "protein1"),
    ("G,,1", "protein1"), ("P42,G,1", "--fasta"), ("protein1,protein2,label\n", "No labelled"),
])
def test_invalid_inputs_fail_before_work(tmp_path, text, error):
    path = tmp_path / "test.CSV"
    path.write_text(text)
    with pytest.raises(ValueError, match=error):
        read_pairs(path)


def test_fasta_lookup_order_and_strict_labels(tmp_path):
    fasta = tmp_path / "seq"
    fasta.mkdir()
    (fasta / "x.fa").write_text(">one\ng\n")
    (fasta / "y.faa").write_text(">two description\nAC\n")
    path = tmp_path / "data.txt"
    path.write_text("\ufeffProtein1  protein2 label\n\nx   y 1\ntwo one 0\none two 0\n")
    rows, pairs = read_pairs(path, fasta)
    assert list(pairs.values()) == [("G", "AC"), ("AC", "G")]
    assert rows[0][0] == rows[2][0] and rows[1][0] != rows[2][0]
    assert [r["label"] for _, r in rows] == ["1", "0", "0"]
    path.write_text("missing two 1")
    with pytest.raises(ValueError, match="missing FASTA ID"):
        read_pairs(path, fasta)
    path.write_text("x two 1")
    (fasta / "z.fa").write_text(">x\nTC\n")
    with pytest.raises(ValueError, match="Conflicting"):
        read_pairs(path, fasta)


def test_csv_all_models_single_sequence_and_resume(tmp_path):
    (tmp_path / "cases.csv").write_text('protein1,protein2,label\n"a",b,1\nb,c,0\na,c,1\n')
    (tmp_path / "seqs.fa").write_text(">a\nG\n>b\nG\n>c\nG\n")
    for binary in ("cf-af2", "cf-ef2", "cf-af3"):
        make_runner(tmp_path / binary, FAKE_CUDA + '\nassert "--a3m" not in flags\n')
    apple_backend(tmp_path)
    args = ["bench", "--no-msa", "-i", "cases.csv", "-o", "scores.tsv", "--model", "all", "--seed", "4", "5", "4",
            "--fasta", "seqs.fa", "--cuda-dir", ".", "--simplefold2-python", str(tmp_path / "apple")]
    run = run_cli(tmp_path, *args)
    root = tmp_path / "scores.work"
    assert run.returncode == 0, run.stderr + (root / "bench_tasks.tsv").read_text()
    assert not (root / "msa").exists()
    table = read_table(tmp_path / "scores.tsv")
    assert list(table[0])[:3] == ["protein1", "protein2", "label"]
    assert [(r["protein1"], r["protein2"], r["label"]) for r in table] == [
        ("a", "b", "1"), ("b", "c", "0"), ("a", "c", "1")]
    assert len({tuple(r.values())[3:] for r in table}) == 1
    assert float(table[0]["simplefold2_iptm"]) == pytest.approx(0.7)
    assert float(table[0]["simplefold2_mean_plddt"]) == 90
    assert float(table[0]["simplefold2_gpde"]) == 2.2
    assert float(table[0]["simplefold2_has_clash"]) == 0
    assert float(table[0]["simplefold2_ipsae"]) == float(table[0]["af2_ipsae"]) > 0
    assert table[0]["af2_ptm"] == ""
    assert "af2_ranking_score" not in table[0]
    assert all(float(table[0]["boltz-2_" + key]) >= 0 for key in COMMON[3:])
    assert len(read_table(root / "bench_tasks.tsv")) == 2 * len(config.MODELS)
    assert len(read_table(root / "bench_rows.tsv")) == 3
    rerun = run_cli(tmp_path, *args, "--pae-cutoff", "2")
    assert rerun.returncode == 0, rerun.stderr
    assert all(r["inference"] == "reused" for r in read_table(root / "bench_tasks.tsv"))
    assert (tmp_path / "requests").read_text().strip() == "4,5 pair_000000001"
    assert float(read_table(tmp_path / "scores.tsv")[0]["simplefold2_ipsae"]) == 0
    assert all((root / r["log"]).is_file() for r in read_table(root / "bench_tasks.tsv"))
    (root / "pairs/pair_000000001/infer/simplefold2_seed-5/fold_confidences.json").write_bytes(b"corrupted")
    recovered = run_cli(tmp_path, *args)
    assert recovered.returncode == 0, recovered.stderr
    assert read_table(tmp_path / "scores.tsv") == table
    assert (tmp_path / "requests").read_text().splitlines() == ["4,5 pair_000000001", "5 pair_000000001"]


def test_reuse_from_native_cif_requires_matching_backend_and_weights(tmp_path):
    (tmp_path / "input.tsv").write_text("G G 1\n")
    binary = tmp_path / "cf-af3"
    make_runner(binary, FAKE_CUDA)
    args = ("bench", "pairs", "--no-msa", "-i", "input.tsv", "--model", "boltz-2", "--cuda-dir", ".",
            "--weights-dir", "weights")
    assert run_cli(tmp_path, *args, "-o", "prior", "--seed", "42").returncode == 0

    def check(output, reuse):
        run = run_cli(tmp_path, *args, "-o", output, "--reuse-from", "prior/bench.tsv")
        assert run.returncode == 0, run.stderr
        row, = read_table(tmp_path / output / "bench_tasks.tsv")
        assert (row["inference"] == "reused") == reuse

    check("same", True)
    manifest = next((tmp_path / "prior/pairs").glob("*/infer/*/prediction.json"))
    info = json.loads(manifest.read_bytes())
    info["weights"] = {"changed": None}
    manifest.write_text(json.dumps(info))
    check("changed", False)


def test_reuse_from_rejects_invalid_or_overlapping_directories(tmp_path):
    (tmp_path / "input.tsv").write_text("G G 1\n")
    source = tmp_path / "prior"
    source.mkdir()
    (source / "pair_plan.json").write_text('{"settings": {"mode": "other"}}')
    for prev, output in [("missing", "out"), ("prior", "out"), ("prior", "prior"), ("prior", "prior/nested")]:
        run = run_cli(tmp_path, "bench", "pairs", "-i", "input.tsv", "-o", output, "--reuse-from", prev)
        assert run.returncode and "--reuse-from" in run.stderr
    assert not (tmp_path / "out").exists()
    assert list(source.iterdir()) == [source / "pair_plan.json"]


def test_corrupt_pae_only_retries_failed_seed_and_retains_other_models(tmp_path):
    (tmp_path / "test.tsv").write_text("g\tG\t0\n")
    make_runner(tmp_path / "cf-af2", FAKE_CUDA)
    apple_backend(tmp_path)
    (tmp_path / "bad").touch()
    args = ["bench", "--no-msa", "-i", "test.tsv", "-o", "out", "--model", "simplefoldv2", "--model", "af2", "--seed", "4", "5",
            "--cuda-dir", ".", "--simplefold2-python", str(tmp_path / "apple")]
    first = run_cli(tmp_path, *args)
    assert first.returncode == 1
    row, = read_table(tmp_path / "out/bench.tsv")
    assert row["af2_iptm"] == "0.8" and row["simplefold2_iptm"] == ""
    tasks = read_table(tmp_path / "out/bench_tasks.tsv")
    assert [r["model"] for r in tasks] == ["simplefold2", "simplefold2", "af2", "af2"]
    assert [r["status"] for r in tasks] == ["ok", "failed", "ok", "ok"]
    assert "order" in tasks[1]["reason"]
    (tmp_path / "bad").unlink()
    second = run_cli(tmp_path, *args)
    assert second.returncode == 0, second.stderr
    assert (tmp_path / "requests").read_text().splitlines() == ["4,5 pair_000000001", "5 pair_000000001"]


def test_msa_is_opt_in_shared_and_partial_failures_are_blank(tmp_path):
    (tmp_path / "data.txt").write_text("g G 1\nG A 0\n")
    make_runner(tmp_path / "cf-af2", FAKE_CUDA + '\nassert "--a3m" in flags\n')
    apple_backend(tmp_path)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "0.a3m").write_text(">one\nG\n")
    args = ["bench", "-i", "data.txt", "-o", "out", "--model", "sf2", "--model", "af2", "--msa-dir", "cache",
            "--cuda-dir", ".", "--simplefold2-python", str(tmp_path / "apple")]
    offline = run_cli(tmp_path, *args, "--msa-offline")
    assert offline.returncode == 1
    rows = read_table(tmp_path / "out/bench.tsv")
    assert rows[0]["af2_iptm"] == rows[0]["simplefold2_iptm"] == "0.8"
    assert rows[1]["af2_iptm"] == rows[1]["simplefold2_iptm"] == ""
    assert [r["stage"] for r in read_table(tmp_path / "out/bench_tasks.tsv")] == ["score", "score", "msa", "msa"]
    assert all((tmp_path / "out" / r["log"]).is_file() for r in read_table(tmp_path / "out/bench_tasks.tsv"))
    with serve_msa() as server:
        (tmp_path / "input.txt").write_text("G G 1\nG G 0\n")
        online = run_cli(tmp_path, "bench", "-i", "input.txt", "-o", "new", "--model", "simplefold2",
                         "--simplefold2-python", str(tmp_path / "apple"), "--msa", "--msa-server", server.url)
        assert online.returncode == 0, online.stderr
        assert server.submitted == ["G"]


def test_crop_shared_across_backends_and_sequence_only_after_crop(tmp_path, monkeypatch):
    setup_disopred(tmp_path, monkeypatch)
    apple_backend(tmp_path)
    sequences = ["AAAAAAAGAAAAAAA", "CCCCCCGCCCCCCCC"]
    (tmp_path / "data.tsv").write_text("\t".join([*sequences, "1"]) + "\n")
    for seq in sequences:
        path = tmp_path / "cache" / seq[0] / "0.a3m"
        path.parent.mkdir(parents=True)
        path.write_text(f">query\n{seq}\n>hit\n{seq.replace('G', seq[0])}\n")
    for mode in ("msa", "no-msa"):
        make_runner(tmp_path / "cf-af2", FAKE_CUDA + f'\nassert ("--a3m" in flags) == {mode == "msa"}\n')
        run = run_cli(tmp_path, "bench", "-i", "data.tsv", "-o", mode, "--model", "af2", "--model", "simplefold2",
                      "--simplefold2-python", str(tmp_path / "apple"), "--crop",
                      "--cuda-dir", ".", "--msa-dir", "cache", "--msa-offline", "--" + mode)
        assert run.returncode == 0, run.stderr + (tmp_path / mode / "bench_tasks.tsv").read_text()
        case = tmp_path / mode / "pairs/pair_000000001"
        manifest = json.loads((case / "infer/af2/prediction.json").read_text())
        assert manifest["trim"]["original_residues"] == {"query": [8, 8], "target": [7, 7]}
        row, = read_table(tmp_path / mode / "bench.tsv")
        assert row["protein1"] == sequences[0] and row["protein2"] == sequences[1]


def test_rejects_in_place_output_and_invalid_input(tmp_path):
    source = tmp_path / "data.tsv"
    source.write_text("G\tG\t0\n")
    run = run_cli(tmp_path, "bench", "-i", "data.tsv", "-o", "data.tsv")
    assert run.returncode and "separate output" in run.stderr
    assert source.read_text() == "G\tG\t0\n"
    source.write_text("G\tG\t1\nA\tA\t-1\n")
    run = run_cli(tmp_path, "bench", "-i", "data.tsv", "-o", "out", "--msa")
    assert run.returncode and ":2: label" in run.stderr
    assert not (tmp_path / "out").exists()


def test_explicit_struct_is_identical_to_default_mode(tmp_path):
    (tmp_path / "pairs.tsv").write_text("G G 1\n")
    make_runner(tmp_path / "cf-af2", FAKE_CUDA)
    args = ("bench", "pairs", "-i", "pairs.tsv", "-o", "out", "--no-msa", "--cuda-dir", ".")
    run = run_cli(tmp_path, *args)
    assert run.returncode == 0, run.stderr
    root = tmp_path / "out"
    expected = (root / "bench.tsv").read_bytes()
    row = read_table(root / "bench.tsv")[0]
    assert "af2m_iptm" in row and "af2_iptm" not in row
    assert "Checkpoint: model_1_multimer_v3" in (root / "infer.log").read_text()
    explicit = run_cli(tmp_path, *args, "--mode", "struct")
    assert explicit.returncode == 0, explicit.stderr
    assert (root / "bench.tsv").read_bytes() == expected
    task, = read_table(root / "bench_tasks.tsv")
    assert (task["model"], task["checkpoint"]) == ("af2m", "model_1_multimer_v3")
    assert task["inference"] == "reused" and "score" not in task
