import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


ENTRYPOINT = Path(__file__).resolve().parents[1] / "main.py"

FAKE_CUDA = '''\
import json
from pathlib import Path
import sys

flags = dict(arg.split("=", 1) for arg in sys.argv[1:])
assert flags["--sequence"] == "G:G"
if "--a3m" in flags:
    for filename in flags["--a3m"].split(","):
        assert Path(filename).read_text().splitlines()[1] == "G"

out = Path(flags["--out"])
runner = Path(sys.argv[0]).name
if runner == "cf-af3":
    assert out.suffix == ".cif"
    out.write_text("""data_test
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM 1 CA GLY A 1 0.0 0.0 0.0
ATOM 2 CA GLY B 1 3.8 0.0 0.0
#
""")
else:
    assert out.suffix == ".pdb"
    first_residue = "UNK" if runner == "cf-af2" else "GLY"
    cb = "ATOM      2  CB  UNK A   1       0.000   0.000   0.000  1.00 90.00           C\\n" if runner == "cf-af2" else ""
    out.write_text(f"""ATOM      1  CA  {first_residue} A   1       0.000   0.000   0.000  1.00 90.00           C
{cb}TER
ATOM      4  CA  GLY B   1       3.800   0.000   0.000  1.00 95.00           C
END
""")
plddt_key = "token_plddts" if runner == "cf-ef2" else "atom_plddts"
plddt = [90, 90, 95] if runner == "cf-af2" else [90, 95]
out.with_name(out.stem + "_confidences.json").write_text(json.dumps({
    plddt_key: plddt, "pae": [[0, 3], [4, 0]],
    "token_chain_ids": ["A", "B"], "token_res_ids": [1, 1],
}))
summary = {"iptm": 0.8, "runner": runner, "checkpoint": flags["--model"]}
if summary["runner"] == "cf-af3":
    summary["chain_pair_iptm"] = [[0, 0.8], [0.8, 0]]
out.with_name(out.stem + "_summary_confidences.json").write_text(json.dumps(summary))
'''


def run_cli(workdir, *args, entrypoint=ENTRYPOINT):
    return subprocess.run(
        [sys.executable, "-B", str(entrypoint), *args], cwd=workdir,
        capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )


def make_inputs(path):
    (path / "query.fa").write_text(">query\nG\n")
    (path / "target.fa").write_text(">target\nG\n")


def make_runner(path, code):
    path.write_text(f"#!{sys.executable}\n" + code)
    path.chmod(0o755)


def test_cuda_models_share_an_ipsae_compatible_output(tmp_path):
    import pandas as pd

    make_inputs(tmp_path)
    make_runner(tmp_path / "cf-af2", FAKE_CUDA)
    make_runner(tmp_path / "cf-af3", FAKE_CUDA)
    make_runner(tmp_path / "cf-ef2", FAKE_CUDA)
    alignment = tmp_path / "msa, cache" / "entry" / "0.a3m"
    alignment.parent.mkdir(parents=True)
    alignment.write_text(">query\nG\n")

    run = run_cli(
        tmp_path, "infer", "-q", "query.fa", "-t", "target.fa", "--model", "all",
        "--cuda-dir", ".", "-a3m", "msa, cache", "-o", "confidences results",
    )
    assert run.returncode == 0, run.stderr
    output = tmp_path / "confidences results"
    expected = {
        "opendde-v2": ("cf-af3", "opendde_v2"),
        "mol-1": ("cf-af3", "mol1"),
        "af2": ("cf-af2", "model_1_multimer_v3"),
        "esmfold2": ("cf-ef2", "ef2"),
        "boltz-2": ("cf-af3", "boltz2"),
    }
    assert {path.name for path in output.iterdir()} == expected.keys()
    for model, (binary, checkpoint) in expected.items():
        summary = json.loads((output / model / "fold_summary_confidences.json").read_text())
        assert (summary["runner"], summary["checkpoint"]) == (binary, checkpoint)

    old_scores = output / "af2" / "fold_10_10.txt"
    old_scores.write_text("\nType ipSAE pDockQ\nmax 0.99 0.99\n")
    scores = tmp_path / "scores.csv"
    run = run_cli(tmp_path, "ipsae", "-i", str(output), "-o", str(scores))
    assert run.returncode == 0, run.stderr
    result = pd.read_csv(scores, index_col=0)
    assert set(result.index) == expected.keys()
    assert result["iptm"].eq(0.8).all()
    assert result["ipsae_error"].isna().all(), result["ipsae_error"]
    assert result["ipsae"].notna().all()
    assert result.loc["af2", "ipsae"] != 0.99
    assert result["pdcokq"].eq(result["pdockq"]).all()
    assert result["pdockq"].eq(result.loc["boltz-2", "pdockq"]).all()
    assert result["pdockq2"].gt(0).all()
    lis = 1 - (3 + 4) / (2 * 12)
    assert result["lis"].to_list() == pytest.approx([lis] * 5, abs=5e-5)
    for column in ("clis", "ilis"):
        assert result[column].to_list() == pytest.approx([lis] * 5, abs=5e-7)
    d0 = 1.24 * (19 - 15) ** (1 / 3) - 1.8
    reactifptm = 1 / (1 + (3 / d0) ** 2)
    assert result["reactifptm"].to_list() == pytest.approx([reactifptm] * 5, abs=5e-7)


def test_failed_run_leaves_no_result_and_can_be_retried(tmp_path):
    make_inputs(tmp_path)
    binary = tmp_path / "cf-af3"
    make_runner(binary, "from pathlib import Path\nPath('result/fold.cif').write_text('partial')\nraise SystemExit(7)\n")
    make_runner(tmp_path / "cf-ef2", FAKE_CUDA)
    args = ("infer", "-q", "query.fa", "-t", "target.fa", "--model", "mol-1", "--cuda-dir", ".", "-o", "out")
    run = run_cli(tmp_path, *args, "--model", "esmfold2")
    assert run.returncode == 1
    assert "exit code 7" in run.stderr
    assert [path.name for path in (tmp_path / "out").iterdir()] == ["esmfold2"]

    make_runner(binary, FAKE_CUDA)
    retry = run_cli(tmp_path, *args)
    assert retry.returncode == 0, retry.stderr
    existing = run_cli(tmp_path, *args)
    assert existing.returncode == 1
    assert "Model output already exists" in existing.stderr


FAKE_MSA = '''\
from pathlib import Path
import sys

subcommand, input_flag, source, output_flag, out = sys.argv[1:]
assert (subcommand, input_flag, output_flag) == ("msa", "--input", "--out_dir")
assert Path(source).suffix == ".fasta"
Path(out, "0.a3m").write_text(Path(source).read_text())
print("Protenix mock stdout")
print("Protenix mock stderr", file=sys.stderr)
'''


def test_run_uses_project_config_for_backend_and_output_layout(tmp_path, monkeypatch):
    import pandas as pd

    checkout = tmp_path / "project"
    scripts = checkout / "scripts"
    scripts.mkdir(parents=True)
    entrypoint = checkout / "main.py"
    shutil.copyfile(ENTRYPOINT, entrypoint)
    names = ("__init__", "config", "utils", "environment", "msa", "msa_cache", "workflow", "infer_cuda", "calc_ipsae", "ipsae")
    for name in names:
        shutil.copyfile(ENTRYPOINT.parent / f"scripts/{name}.py", scripts / f"{name}.py")
    settings = scripts / "config.py"
    source = settings.read_text().replace('STRUCTURE_STEM = "fold"', 'STRUCTURE_STEM = "structure"')
    settings.write_text(source + '''\n
MSA_SERVER_URL = "https://msa.example.invalid/api"
RESULT_DIRS = {"msa": "alignments/cache", "infer": "models", "score": "metrics"}
STAGE_LOG_PATTERN = "step-{stage}.log"
A3M_FILENAME = "alignment.a3m"
SCORES_FILENAME = "summary.csv"
SCORE_PAE_CUTOFF = 9.5
WEIGHTS_DIR = Path("configured-weights")
''')
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(tmp_path / "runtime"))
    monkeypatch.delenv("MMSEQS_SERVICE_HOST_URL", raising=False)
    make_inputs(tmp_path)
    make_runner(tmp_path / "protenix", FAKE_MSA + 'import os\nassert os.environ["MMSEQS_SERVICE_HOST_URL"] == "https://msa.example.invalid/api"\n')
    make_runner(tmp_path / "cf-af2", FAKE_CUDA + 'assert Path(flags["--weights-dir"]).name == "configured-weights"\n')

    result = run_cli(
        tmp_path, "run", "-q", "query.fa", "-t", "target.fa", "--model", "af2",
        "--cuda-dir", ".", "--protenix", "./protenix", "--result-dir", "configured", entrypoint=entrypoint,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    root = tmp_path / "configured"
    assert (root / "inputs.json").is_file()
    assert (root / "step-msa.log").is_file()
    assert len(list((root / "alignments/cache").rglob("alignment.a3m"))) == 1
    assert (root / "models/af2/structure.cif").is_file()
    scores = pd.read_csv(root / "metrics/summary.csv", index_col=0)
    assert scores.loc["af2", "pae_cutoff"] == 9.5


def test_msa_outputs_alignments_for_both_query_and_target(tmp_path):
    from scripts.infer_cuda import find_alignments

    (tmp_path / "query.fa").write_text(">query_a\nG\n>shared_query\nA\n")
    (tmp_path / "target.fa").write_text(">target_b\nV\n>shared_target\nA\n")
    make_runner(tmp_path / "protenix", FAKE_MSA)
    result = run_cli(
        tmp_path, "msa", "-q", "query.fa", "-t", "target.fa",
        "--protenix", "./protenix", "--result-dir", "paired",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    root = tmp_path / "paired"
    query_msa, target_msa = find_alignments(root / "msa", ("G", "V"))
    assert query_msa.read_text().splitlines()[1] == "G"
    assert target_msa.read_text().splitlines()[1] == "V"
    log = (root / "msa.log").read_text()
    assert f"query query_a -> {query_msa}" in log
    assert f"target target_b -> {target_msa}" in log
    shared_msa = next(path for path in (root / "msa").rglob("0.a3m") if path.read_text().splitlines()[1] == "A")
    assert f"query shared_query -> {shared_msa}" in log
    assert f"target shared_target -> {shared_msa}" in log
    assert len(list((root / "msa").rglob("0.a3m"))) == 3


def test_msa_and_infer_share_validated_cache_lookup(tmp_path):
    from scripts.infer_cuda import find_alignments
    from scripts.utils import md5_str, read_hash_dir_map, write_hash_dir_map

    (tmp_path / "query.fa").write_text(">query\nG\n")
    (tmp_path / "target.fa").write_text(">target\nV\n")
    root = tmp_path / "pair"
    cache = root / "msa"
    for folder, data in (("legacy", "#1\t1\n>query\nG\n"), ("stale", ">other\nA\n")):
        (cache / folder).mkdir(parents=True)
        (cache / folder / "0.a3m").write_text(data)
    stale_index = [(md5_str("G"), "stale"), (md5_str("A"), "stale")]
    write_hash_dir_map(cache / "hash_dir_map.tsv", stale_index)

    only_target = FAKE_MSA.replace(
        'Path(out, "0.a3m").write_text',
        'assert Path(source).read_text().splitlines()[1] == "V"\nPath(out, "0.a3m").write_text',
    )
    make_runner(tmp_path / "protenix", only_target)
    args = ("msa", "-q", "query.fa", "-t", "target.fa", "--result-dir", "pair")
    result = run_cli(tmp_path, *args, "--protenix", "./protenix")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "MSA cache: 1 reused, 1 missing" in (root / "msa.log").read_text()
    index = read_hash_dir_map(cache)
    assert index[md5_str("G")] == cache / "legacy"
    assert index[md5_str("A")] == cache / "stale"

    write_hash_dir_map(cache / "hash_dir_map.tsv", stale_index)
    assert find_alignments(cache, ("G", "V")) == [cache / "legacy/0.a3m", index[md5_str("V")] / "0.a3m"]
    reuse = run_cli(tmp_path, *args, "--protenix", "./unavailable")
    assert reuse.returncode == 0, reuse.stdout + reuse.stderr
    assert "MSA cache: 2 reused, 0 missing" in (root / "msa.log").read_text()


def test_msa_publishes_only_valid_outputs_and_identifies_missing_chain(tmp_path):
    from scripts.utils import md5_str, read_hash_dir_map

    (tmp_path / "query.fa").write_text(">query\nG\n")
    (tmp_path / "target.fa").write_text(">target\nV\n")
    mismatched = FAKE_MSA.replace("Path(source).read_text()", "'>query\\nG\\n'")
    make_runner(tmp_path / "protenix", mismatched)
    result = run_cli(
        tmp_path, "msa", "-q", "query.fa", "-t", "target.fa",
        "--protenix", "./protenix", "--result-dir", "pair",
    )
    assert result.returncode == 1
    assert "No valid A3M for target target" in result.stdout
    cache = tmp_path / "pair/msa"
    assert list(read_hash_dir_map(cache)) == [md5_str("G")]
    assert len(list(cache.rglob("0.a3m"))) == 1
    assert not list(cache.glob(".msa-work-*"))


@pytest.mark.parametrize("stage", ("msa", "infer", "score"))
def test_stage_help_shows_the_shared_directory_without_creating_it(tmp_path, stage):
    result = run_cli(tmp_path, stage, "--result-dir", "help-only", "--help")
    assert result.returncode == 0, result.stderr
    assert "--result-dir" in result.stdout
    assert not (tmp_path / "help-only").exists()


def test_direct_msa_resolves_relative_paths_and_reports_missing_input(tmp_path):
    make_inputs(tmp_path)
    make_runner(tmp_path / "protenix", FAKE_MSA)
    args = ("msa", "--protenix", "./protenix", "-o", "msa-output")
    result = run_cli(tmp_path, *args, "-q", "query.fa", "-t", "target.fa")
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(list((tmp_path / "msa-output").rglob("0.a3m"))) == 1

    missing = run_cli(tmp_path, *args, "-i", "missing.fa")
    assert missing.returncode != 0
    assert "missing.fa" in missing.stderr


def test_result_directory_rejects_a_changed_pair(tmp_path):
    make_inputs(tmp_path)
    make_runner(tmp_path / "protenix", FAKE_MSA)
    (tmp_path / "alternate.fa").write_text(">other_target\nA\n")
    msa = ("--protenix", "./protenix")
    infer = ("--model", "af2", "--cuda-dir", ".")
    path = ("--result-dir", "pair", "-q", "query.fa")
    initial = run_cli(tmp_path, "msa", *path, "-t", "target.fa", *msa)
    assert initial.returncode == 0, initial.stdout + initial.stderr

    for stage, options in (("msa", msa), ("infer", infer), ("run", (*msa, *infer))):
        changed = run_cli(tmp_path, stage, *path, "-t", "alternate.fa", *options)
        assert changed.returncode != 0
        assert "Input changed" in changed.stdout + changed.stderr
        assert ": target. Use a new --result-dir" in changed.stdout + changed.stderr
    assert not (tmp_path / "pair/infer").exists()
    assert len(list((tmp_path / "pair/msa").rglob("0.a3m"))) == 1


def test_run_scores_partial_results_and_reuses_completed_predictions(tmp_path):
    import pandas as pd

    make_inputs(tmp_path)
    make_runner(tmp_path / "protenix", FAKE_MSA)
    make_runner(tmp_path / "cf-af2", FAKE_CUDA)
    binary = tmp_path / "cf-af3"
    make_runner(binary, "raise SystemExit(17)\n")
    args = (
        "run", "-q", "query.fa", "-t", "target.fa", "--protenix", "./protenix",
        "--cuda-dir", ".", "--model", "af2", "--model", "boltz-2", "--result-dir", "resumable",
    )
    first = run_cli(tmp_path, *args)
    assert first.returncode == 1
    assert "infer: boltz-2: CUDA runner exit code 17" in first.stdout
    assert "[infer] PARTIAL" in first.stdout
    root = tmp_path / "resumable"
    scores_csv = root / "score/scores.csv"
    assert list(pd.read_csv(scores_csv, index_col=0).index) == ["af2"]
    initial_structure = root / "infer/af2/fold.cif"
    original_mtime = initial_structure.stat().st_mtime_ns

    make_runner(binary, FAKE_CUDA)
    second = run_cli(tmp_path, *args)
    assert second.returncode == 0, second.stdout + second.stderr
    assert "Reused af2" in second.stdout and "Running boltz-2" in second.stdout
    assert initial_structure.stat().st_mtime_ns == original_mtime
    assert set(pd.read_csv(scores_csv, index_col=0).index) == {"af2", "boltz-2"}

    changed = run_cli(tmp_path, *args, "--weights-dir", "different-weights")
    assert changed.returncode == 1
    assert "without a matching completed prediction" in changed.stdout
    assert "[score] SKIPPED" in changed.stdout
    assert initial_structure.stat().st_mtime_ns == original_mtime


def test_run_collects_outputs_and_step_logs_in_one_directory(tmp_path):
    import pandas as pd

    make_inputs(tmp_path)
    make_runner(tmp_path / "cf-af2", FAKE_CUDA)
    make_runner(tmp_path / "protenix", FAKE_MSA)
    run = run_cli(
        tmp_path, "run", "-q", "query.fa", "-t", "target.fa", "--model", "af2",
        "--cuda-dir", ".", "--protenix", "./protenix", "-o", "case results",
    )
    assert run.returncode == 0, run.stdout + run.stderr
    root = tmp_path / "case results"
    assert sorted(str(path.relative_to(root)) for path in root.rglob("*.log")) == ["infer.log", "msa.log", "score.log"]
    for stage in ("msa", "infer", "score"):
        log = (root / f"{stage}.log").read_text()
        for section in ("Options in effect:", "Start time:", "End time:", "Status: OK", "Exit code: 0"):
            assert section in log
    msa_log = (root / "msa.log").read_text()
    assert "Protenix mock stdout" in msa_log and "Protenix mock stderr" in msa_log
    assert len(list((root / "msa").rglob("0.a3m"))) == 1
    assert (root / "infer/af2/fold.cif").is_file()
    assert not (root / "infer/af2/fold_10_10.txt").exists()
    assert (root / "score/af2/fold_10_10.txt").is_file()
    assert (root / "score/scores.csv").is_file()

    rescore = run_cli(tmp_path, "score", "--result-dir=case results", "--pae-cutoff", "9")
    assert rescore.returncode == 0, rescore.stdout + rescore.stderr
    assert (root / "score/af2/fold_09_10.txt").is_file()
    assert (root / "score.log").read_text().count("Status: OK") == 2

    rescore = run_cli(tmp_path, "score", "--result-dir", "case results", "--pae-cutoff", "10.5", "--dist-cutoff", "10.2")
    assert rescore.returncode == 0, rescore.stdout + rescore.stderr
    report = root / "score/af2/fold_10.5_10.2.txt"
    assert "10.5  10.2" in report.read_text()
    assert (root / "score/af2/fold_10_10.txt").is_file()
    scores = pd.read_csv(root / "score/scores.csv", index_col=0)
    assert scores.loc["af2", ["pae_cutoff", "dist_cutoff"]].tolist() == [10.5, 10.2]

    msa = run_cli(tmp_path, "msa", "-i", "query.fa", "--protenix", "./protenix", "--result-dir", "manual")
    assert msa.returncode == 0, msa.stdout + msa.stderr
    infer = run_cli(
        tmp_path, "infer", "-q", "query.fa", "-t", "target.fa", "--model", "af2",
        "--cuda-dir", ".", "--result-dir", "manual",
    )
    assert infer.returncode == 0, infer.stdout + infer.stderr
    assert (tmp_path / "manual/infer/af2/fold.cif").is_file()


def test_run_stops_on_failed_msa_and_records_skipped_steps(tmp_path):
    make_inputs(tmp_path)
    make_runner(tmp_path / "protenix", FAKE_MSA + "raise SystemExit(17)\n")
    run = run_cli(
        tmp_path, "run", "-q", "query.fa", "-t", "target.fa", "--model", "af2",
        "--protenix", "./protenix", "--result-dir", "failed",
    )
    assert run.returncode == 1, run.stdout + run.stderr
    root = tmp_path / "failed"
    assert not list((root / "msa").rglob("0.a3m"))
    log = (root / "msa.log").read_text()
    assert "Status: FAILED" in log and "code=17" in log
    for stage in ("infer", "score"):
        assert "Status: SKIPPED" in (root / f"{stage}.log").read_text()
        assert not (root / stage).exists()
