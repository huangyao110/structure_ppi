"""Exercise the batch CLI with local-only services and synthetic, dimensionally valid outputs."""

import json
from types import SimpleNamespace
from threading import Barrier

from scripts import case_pipeline, pair_batch
from scripts.run_report import predictions
from test_infer_cuda import FAKE_CUDA, make_runner, read_table, run_cli, serve_msa


def fake_cif(chains):
    from Bio.SeqUtils import seq3
    fields = ("group_PDB", "id", "label_atom_id", "label_comp_id", "label_asym_id",
              "label_seq_id", "Cartn_x", "Cartn_y", "Cartn_z")
    lines = ["data_test", "loop_", *("_atom_site." + f for f in fields)]
    for k, chain in enumerate(chains):
        for i, aa in enumerate(chain["sequence"], 1):
            lines.append(f"ATOM {len(lines)-9} CA {seq3(aa).upper()} {'AB'[k]} {i} {i} {k} 0")
    return "\n".join(lines) + "\n#\n"


def script_cif():
    from inspect import getsource
    return getsource(fake_cif)


def setup_batch(root):
    (root / "q.fa").write_text(">q\nG\n")
    (root / "t.fa").write_text(">first\nA\n>duplicate\nA\n>other\nC\n")
    make_runner(root / "cf-af3", FAKE_CUDA.replace('== "G:G"', 'in ("G:A", "G:C")')
                .replace('== "G"', 'in ("G", "A", "C")') + '''
out.write_text(out.read_text().replace("GLY B", "ALA B" if flags["--sequence"] == "G:A" else "CYS B"))
''')
    return ["-q", "q.fa", "-t", "t.fa", "--cuda-dir", ".", "-o", "out"]


def test_multirecord_run_offline_and_recovery(tmp_path):
    args = ["run", *setup_batch(tmp_path), "--model", "boltz-2", "--seed", "4", "5"]
    root = tmp_path / "out"
    with serve_msa() as server:
        args += ["--msa-server", server.url]
        denied = run_cli(tmp_path, *args, "--msa-offline")
        assert denied.returncode == 1 and not server.requests
        assert all(r["stage"] == "msa" and r["status"] == "failed" for r in read_table(root / "pair_tasks.tsv"))
        run = run_cli(tmp_path, *args)
        assert run.returncode == 0, run.stdout + run.stderr
        retry = run_cli(tmp_path, *args, "--msa-offline")
        assert retry.returncode == 0, retry.stdout + retry.stderr
        assert sorted(server.submitted) == ["A", "C", "G"]
    rows = read_table(root / "pair_tasks.tsv")
    assert len(rows) == 4 and all(r["inference"] == "reused" and r["status"] == "ok" for r in rows)
    assert all((root / r["structure"]).is_file() for r in rows)
    assert len(read_table(root / "pairs.tsv")) == 3
    assert json.loads((root / "batch_metrics.json").read_text())["reused"] == 4


def test_screen_resume_aliases_and_shared_msa(tmp_path, monkeypatch):
    monkeypatch.setenv("STRUCTPPI_PROGRESS", "1")
    args = ["screen", *setup_batch(tmp_path), "--simplefold2-python", str(tmp_path / "apple"),
            "--top-k", "2", "--af-model", "boltz-2"]
    make_runner(tmp_path / "apple", script_cif() + '''
import sys, json
from pathlib import Path
here = Path(sys.argv[0]).parent
out = Path(sys.argv[sys.argv.index("--out")+1])
queries = json.loads(Path(sys.argv[sys.argv.index("--input")+1]).read_text())["queries"]
assert sys.argv[sys.argv.index("--msa-mode")+1] == "provided"
for pair in queries.values():
    for chain in pair["chains"]:
        path = Path(chain["main_msa_file_paths"])
        assert (here / "out/msa") in path.parents and path.read_text().splitlines()[1] == chain["sequence"]
with (here / "requests").open("a") as log:
    print(" ".join(queries), file=log)
for name, pair in queries.items():
    seed = out / name / "seed_42"
    seed.mkdir(parents=True)
    (seed / (name + "_seed_42_sample_0.cif")).write_text(fake_cif(pair["chains"]))
    if name.endswith("3") and not (here / "recover").exists():
        continue
    (seed / (name + "_seed_42_confidences.json")).write_text(json.dumps({"iptm":0.8 if name.endswith("1") else 0.7}))
''')
    root = tmp_path / "out"
    with serve_msa() as server:
        args += ["--msa-server", server.url]
        first = run_cli(tmp_path, *args)
        assert first.returncode == 1 and sorted(server.submitted) == ["A", "C", "G"]
        assert "failed=1" in first.stderr and "Refine:" not in first.stderr
        assert not any(r["selected"] == "1" for r in read_table(root / "screen.tsv"))
        (tmp_path / "recover").touch()
        run = run_cli(tmp_path, *args)
        assert run.returncode == 0, run.stdout + run.stderr
        rows = read_table(root / "screen.tsv")
        assert [r["target"] for r in rows if r["selected"] == "1"] == ["first", "other"]
        assert rows[-1]["canonical_pair"] == rows[0]["pair"] and rows[-1]["inference"] == "alias"
        assert sorted(server.submitted) == ["A", "C", "G"]
        assert all((root / "selected" / r["pair"] / "af/summary.tsv").exists() for r in rows[:2])
        retry = run_cli(tmp_path, *args, "--msa-offline")
        assert retry.returncode == 0, retry.stdout + retry.stderr
        for phase in ("Screen:", "Refine:"):
            assert any(phase in line and "2/2" in line and "reused=2" in line for line in retry.stderr.splitlines())
        assert all(r["inference"] == "reused" for r in read_table(root / "pair_tasks.tsv"))
        assert (tmp_path / "requests").read_text().splitlines() == ["pair_000000001 pair_000000003", "pair_000000003"]
        (root / rows[0]["structure"]).write_text("broken")
        repaired = run_cli(tmp_path, *args)
        assert repaired.returncode == 0
        assert (tmp_path / "requests").read_text().splitlines()[-1] == "pair_000000001"
        changed = run_cli(tmp_path, *args, "--seed", "3")
        assert changed.returncode == 1 and "settings changed" in changed.stderr


def test_independent_gpu_concurrency(tmp_path, monkeypatch):
    groups = tuple((str(i),) for i in range(8))
    args = SimpleNamespace(device_groups=groups, msa_cpu=1, score_workers=1, batch_size=16)
    waiting = Barrier(8, timeout=10)
    observed = {}
    pairs = {str(i): (("q", "G"), ("t", "A" * i)) for i in range(1, 17)}

    def prepare(root, refs, args, accept):
        paths = []
        for seq in {"G", *("A" * i for i in range(1, 17))}:
            path = root / (seq + ".a3m")
            path.write_text(">q\n" + seq + "\n")
            paths.append(path)
        accept(paths)
        return ""

    def predict(root, ready, rows, *args, devices, **kwargs):
        observed[devices] = set(ready)
        waiting.wait()
        for p in ready:
            rows[p][0].update(stage="infer", status="failed", reason="simulation")

    monkeypatch.setattr(pair_batch, "prepare_msa", prepare)
    monkeypatch.setattr(pair_batch, "run_predictions", predict)
    assert pair_batch.run_pairs(tmp_path, pairs, list(predictions(["af2"], None)), args, selected=True) == 1
    assert set(observed) == set(groups)
    assert len(set.union(*observed.values())) == 16


def test_balance_long_and_short_cases():
    pending = [1000, 990, 100, 90]
    refs = {n: SimpleNamespace(sequences=("G" * n,)) for n in pending}
    batch = case_pipeline.balanced_batch(pending, 2, 2, refs)
    assert batch == [1000, 90]
    assert pending == [990, 100]


def test_evaluate_screen_against_labels_and_direct_af(tmp_path):
    args = setup_batch(tmp_path)
    make_runner(tmp_path / "apple", script_cif() + '''
from pathlib import Path
import sys, json
out = Path(sys.argv[sys.argv.index("--out")+1])
for name, pair in json.loads(Path(sys.argv[sys.argv.index("--input")+1]).read_text())["queries"].items():
    seed = out / name / "seed_42"
    seed.mkdir(parents=True)
    (seed / (name + "_seed_42_sample_0.cif")).write_text(fake_cif(pair["chains"]))
    (seed / (name + "_seed_42_confidences.json")).write_text(json.dumps({"iptm":0.9 if name.endswith("1") else 0.7}))
''')
    with serve_msa() as server:
        direct = run_cli(tmp_path, "run", *args[:-2], "-o", "direct", "--model", "boltz-2", "--msa-server", server.url)
        assert not direct.returncode, direct.stdout + direct.stderr
        screen = run_cli(tmp_path, "screen", *args, "--top-k", "1", "--simplefold2-python", str(tmp_path / "apple"),
                         "--af-model", "boltz-2", "--msa-server", server.url)
        assert not screen.returncode, screen.stdout + screen.stderr
    labels = tmp_path / "labels.tsv"
    labels.write_text("pair\tlabel\npair_000000001\t1\npair_000000003\t1\n")
    cmd = ["evaluate-screen", "-i", "out", "--baseline", "direct", "--labels", str(labels)]
    run = run_cli(tmp_path, *cmd)
    assert not run.returncode, run.stdout + run.stderr
    report = json.loads(run.stdout)
    assert report["labels"]["recall_at_k"] == 0.5 and report["labels"]["precision_at_k"] == 1
    assert report["af_top_k_overlap"] == {"boltz-2": 1.0}
    assert report["wall_speedup"] > 0
    other = json.loads(run_cli(tmp_path, *cmd, "--top-k", "2").stdout)
    assert "wall_speedup" not in other and other["labels"]["recall_at_k"] == 1
    labels.write_text("pair\tlabel\npair_000000001\t1\n")
    assert run_cli(tmp_path, *cmd).returncode == 1
