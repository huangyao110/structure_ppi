"""Public workflows, legacy command routes and offline input handling."""

import argparse
import json
import shlex
from pathlib import Path

import pytest

from main import SUBCOMMANDS, run_subcommand
from scripts import cli_options, config, environment
from scripts.utils import build_hash_output_dir, md5_str
from test_infer_cuda import make_inputs, read_table, run_cli
from test_pair_batch import setup_batch


def successful(root, *args):
    run = run_cli(root, *args)
    assert run.returncode == 0, run.stdout + run.stderr
    return run.stdout


def test_every_command_has_parseable_offline_examples(tmp_path, monkeypatch):
    assert set(SUBCOMMANDS) == {name for name in cli_options.EXAMPLES if " " not in name}
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(tmp_path))
    (tmp_path / config.RUNTIME_FILENAME).write_text("invalid json")
    monkeypatch.setattr(environment, "apply_runtime", lambda _: None)

    class Parsed(Exception):
        pass

    parse = argparse.ArgumentParser.parse_args

    def parse_only(parser, *args, **kwargs):
        parse(parser, *args, **kwargs)
        raise Parsed

    # Stop after real argument parsing, before opening inputs or installing anything.
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse_only)
    for command, examples in cli_options.EXAMPLES.items():
        help_text = successful(tmp_path, *command.split(), "--help")
        assert cli_options.examples(command) in help_text
        for args in examples:
            name, *argv = shlex.split(f"{command} {args}")
            with pytest.raises(Parsed):
                run_subcommand(name, argv)


def test_public_commands_and_compatibility(tmp_path):
    names = {"run", "screen", "bench", "msa", "trim", "infer", "score", "export", "models", "doctor", "update"}
    assert set(SUBCOMMANDS) == names
    help_text = successful(tmp_path, "--help")
    for old in ("create", "ipsae", "rename-msa", "to-infer", "to-infer-pairs", "to-proteinx",
                "esmfold2-embed", "esmfold2-fold", "evaluate-screen"):
        assert f"    {old} " not in help_text
        legacy_help = successful(tmp_path, old, "--help")
        assert "usage:" in legacy_help and "示例" in legacy_help
    for old, route in (("create", ["doctor", "create"]), ("evaluate-screen", ["bench", "screen"]),
                       ("ipsae", ["score"])):
        assert successful(tmp_path, old, "--help") == successful(tmp_path, *route, "--help")
    assert "--chains" not in successful(tmp_path, "bench", "pairs", "--help")
    assert "--crop" not in successful(tmp_path, "bench", "structure", "--help")


def test_models_is_offline_and_lists_usable_names(tmp_path, monkeypatch):
    from unicodedata import east_asian_width

    # Even a broken managed runtime should not prevent reading model help.
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(tmp_path))
    (tmp_path / config.RUNTIME_FILENAME).write_text("invalid json")
    listing = successful(tmp_path, "models")
    assert listing.strip() in successful(tmp_path, "models", "--help")
    assert "models" in successful(tmp_path, "--help")
    table = listing.split("\n\n", 1)[0].splitlines()
    assert len(table) == len(config.MODELS) + 2
    assert "支持 MSA" in table[0] and "--model" in table[0]
    assert len(table[1]) <= 80
    expected = [i for i, char in enumerate(table[1]) if char == "+"]
    for line in [table[0], *table[2:]]:
        assert [sum(2 if east_asian_width(c) in "WF" else 1 for c in line[:i])
                for i, char in enumerate(line) if char == "|"] == expected
    for line, (key, spec) in zip(table[2:], config.MODELS.items(), strict=True):
        name, release, option, alias, msa = [cell.strip() for cell in line.split("|")]
        assert (name, release, option) == (spec.name, spec.release, key)
        assert config.model_name(option) == key
        assert msa == ("是" if spec.supports_msa else "否")
        assert alias == "-" if not spec.aliases else config.model_name(alias) == key
    assert "ef2.1-fast" in listing and "sf2" in listing and "2.0.0" in listing
    assert all(variant in listing for variant in config.SF2_VARIANTS)
    assert run_cli(tmp_path, "models", "--unknown").returncode == 2


@pytest.mark.parametrize("route", [("run",), ("infer",), ("trim",), ("bench", "pairs")])
def test_crop_no_longer_accepts_a_tool_directory(tmp_path, route):
    assert "--disopred-dir" not in successful(tmp_path, *route, "--help")
    inputs = ["-i", "input.tsv"] if route[0] == "bench" else ["-q", "q.fa", "-t", "t.fa"]
    if route[0] != "trim":
        inputs += ["--model", "af2", "--crop"]
    result = run_cli(tmp_path, *route, *inputs, "-o", "out", "--disopred-dir", "tools")
    assert result.returncode == 2 and "unrecognized arguments: --disopred-dir" in result.stderr
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("command", [("run",), ("infer",), ("screen",), ("bench", "pairs"), ("doctor",)])
def test_prediction_help_is_model_focused(tmp_path, command):
    help_text = successful(tmp_path, *command, "--help")
    assert "--model" in help_text and "--sf-version" in help_text
    for private in ("--backend", "--sampler", "--simplefold2-python", "--offload-plm", "--esm-python"):
        assert private not in help_text


def test_model_list_and_repeated_flags_have_the_same_plan(tmp_path):
    make_inputs(tmp_path)
    opts = ["run", "-q", "query.fa", "-t", "target.fa", "--seed", "1", "2", "--dry-run"]
    compact = successful(tmp_path, *opts, "--model", "af2", "sf2", "af2", "--crop")
    legacy = successful(tmp_path, *opts, "--model", "af2", "--model", "simplefold2", "--trim-disorder")
    assert compact == legacy and "4 predictions" in compact
    assert run_cli(tmp_path, *opts, "--model", "af2", "unknown").returncode == 2


def test_compact_run_preserves_version_and_reuses_previous_results(tmp_path):
    from test_bench_pairs import apple_backend
    from test_infer_cuda import FAKE_CUDA, make_runner

    make_inputs(tmp_path)
    make_runner(tmp_path / "cf-af2", FAKE_CUDA)
    apple_backend(tmp_path)
    args = ["run", "-q", "query.fa", "-t", "target.fa", "-o", "out", "--no-msa",
            "--cuda-dir", ".", "--simplefold2-python", str(tmp_path / "apple"), "--sampler", "reference"]
    successful(tmp_path, *args, "--model", "af2", "sf2", "--sf-version", "155m")
    root = tmp_path / "out"
    record = json.loads((root / "infer/simplefold2/prediction.json").read_text())
    assert record["checkpoint"] == "simplefold2_155m"
    successful(tmp_path, *args, "--model", "af2", "--model", "simplefold2", "--sf-model", "simplefold2_155m")
    tasks = read_table(root / "tasks.tsv")
    assert [(r["model"], r["inference"]) for r in tasks] == [("af2", "reused"), ("simplefold2", "reused")]


def test_export_modes_and_old_commands(tmp_path):
    make_inputs(tmp_path)
    cache = tmp_path / "cache"
    for seq in ("G", "A"):
        folder = cache / ("old_" + seq)
        folder.mkdir(parents=True)
        (folder / "0.a3m").write_text(f">query\n{seq}\n")
    (tmp_path / "target.fa").write_text(">t1\nG\n>t2\nA\n")
    args = ["-q", "query.fa", "-t", "target.fa", "-a3m", "cache"]
    successful(tmp_path, "export", *args, "--format", "proteinx", "-o", "new.json")
    successful(tmp_path, "to-infer", *args, "-o", "legacy.json")
    successful(tmp_path, "to-proteinx", *args, "-o", "older.json")
    assert len({(tmp_path / f"{name}.json").read_bytes() for name in ("new", "legacy", "older")}) == 1
    assert [e["name"] for e in json.loads((tmp_path / "new.json").read_text())] == ["query_t1", "query_t2"]
    successful(tmp_path, "to-infer", *args, "--format", "boltz", "-o", "all")
    assert len(list((tmp_path / "all").glob("*.fasta"))) == 2

    (tmp_path / "proteins.fa").write_text(">query\nG\n>t1\nG\n>t2\nA\n")
    (tmp_path / "table.csv").write_text("protein1,protein2,label\nquery,t2,0\n")
    listed = ["--pairs", "table.csv", "--fasta", "proteins.fa", "--msa-dir", "cache"]
    successful(tmp_path, "export", *listed, "--format", "proteinx", "-o", "pairs.json")
    assert json.loads((tmp_path / "pairs.json").read_text()) == [json.loads((tmp_path / "new.json").read_text())[1]]
    successful(tmp_path, "export", *listed, "--format", "boltz", "-o", "pairs")
    folder = tmp_path / "separate"
    folder.mkdir()
    (folder / "query.fasta").write_text(">one\nG\n")
    (folder / "t2.fasta").write_text(">two\nA\n")
    (tmp_path / "pairs.tsv").write_text("query\tt2\n")
    successful(tmp_path, "to-infer-pairs", "-p", "pairs.tsv", "-f", "separate", "--a3m_dir", "cache", "-o", "old")
    (first,) = (tmp_path / "pairs").glob("*.fasta")
    assert (tmp_path / "old" / first.name).read_bytes() == first.read_bytes()
    assert f">T|protein|{cache / 'old_A/0.a3m'}" in first.read_text()
    (cache / "old_A/0.a3m").unlink()
    failed = run_cli(tmp_path, "export", *args, "-o", "missing.json")
    assert failed.returncode == 1 and "Missing MSA" in failed.stderr and not (tmp_path / "missing.json").exists()


def test_rename_is_optional_and_dry_run_never_moves_data(tmp_path):
    msa = tmp_path / "cache"
    msa.mkdir()
    (msa / "0.a3m").write_text(">query\nG\n")
    other = msa / "notes.txt"
    other.write_text("keep")
    successful(tmp_path, "rename-msa", "cache", "--dry-run")
    assert not (msa / config.MSA_INDEX_FILENAME).exists() and (msa / "0.a3m").exists()
    successful(tmp_path, "rename-msa", "cache")
    path = build_hash_output_dir(msa, md5_str("G"), config.MSA_HASH_DEPTH)
    assert (path / "0.a3m").exists() and other.read_text() == "keep"
    assert (msa / config.MSA_INDEX_FILENAME).is_file()


def test_screen_labels_by_id_sequence_alias_and_legacy(tmp_path):
    args = setup_batch(tmp_path)
    successful(tmp_path, "screen", *args, "--model", "boltz-2", "--no-msa", "--top-k", "1")
    rows = read_table(tmp_path / "out/screen.tsv")
    selected = next(row for row in rows if row["selected"] == "1")
    expected = int(selected["target"] == "first")
    labels = tmp_path / "labels.tsv"
    for content in ("protein1,protein2,label\nq,other,0\nq,duplicate,1\nq,first,1\n",
                    "G C 0\nG A 1\n",
                    "pair\tlabel\npair_000000001\t1\npair_000000003\t0\n"):
        labels.write_text(content)
        args = ["-i", "out", "--labels", "labels.tsv"]
        result = json.loads(successful(tmp_path, "bench", "screen", *args))
        assert result == json.loads(successful(tmp_path, "evaluate-screen", *args))
        assert result["labels"]["recall_at_k"] == expected and result["unique_pairs"] == 2
        assert json.loads(successful(tmp_path, "bench", "screen", *args, "--top-k", "2"))["labels"]["recall_at_k"] == 1
    labels.write_text("a\tb\t1\na\tc\t0\n")
    (tmp_path / "lookup.fa").write_text(">a\nG\n>b\nA\n>c\nC\n")
    successful(tmp_path, "bench", "screen", *args, "--fasta", "lookup.fa")
    labels.write_text("q\tfirst\t1\nq\tduplicate\t0\nq\tother\t1\n")
    fail = run_cli(tmp_path, "bench", "screen", *args)
    assert fail.returncode == 1 and "conflicting labels" in fail.stderr


def test_python_only_managed_runtime(tmp_path, monkeypatch):
    import sys

    root = tmp_path / "runtime"
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(root))
    monkeypatch.setattr(environment, "install_venv", lambda *args: Path(sys.executable))
    monkeypatch.setattr(environment, "choose_esm", lambda *args: Path(sys.executable))
    monkeypatch.setattr(environment, "probe", lambda *args: (True, ""))
    monkeypatch.setattr(environment, "cuda_driver", lambda: (True, "ready"))
    monkeypatch.setattr(environment, "gpu_information", lambda: (True, "ready", []))
    monkeypatch.setattr(environment, "find_cuda_backend", lambda *args: pytest.fail("unexpected native dependency"))
    assert environment.main(["doctor", "create", "--skip-weights", "--model", "esmfold2", "--backend", "python"]) == 0
    assert environment.read_runtime(root)["esm_backend"] == "python"
    assert environment.main(["doctor", "--quick"]) == 0


def test_python_esmfold2_variants_resolve_independent_checkpoints(monkeypatch):
    import argparse
    from scripts import cli_options, infer_cuda

    monkeypatch.delenv("ESMFOLD2_MODEL", raising=False)
    monkeypatch.delenv("ESMFOLD2_PYTHON", raising=False)
    parser = argparse.ArgumentParser()
    cli_options.add_models(parser)
    cli_options.add_msa_options(parser)
    cli_options.add_execution(parser)
    models = ("esmfold2", "esmfold2.1", "esmfold2-fast", "esmfold2.1-fast")
    flags = ["--backend", "python", "--model", *models]
    args = cli_options.parse_prediction_args(parser, flags)
    runners = {}
    assert [infer_cuda.resolve_backend(m, args, runners).metadata()["checkpoint"] for m in models] == [
        "biohub/ESMFold2", "biohub/ESMFold2.1", "biohub/ESMFold2-Fast", "biohub/ESMFold2.1-Fast"]
    assert not environment.selected_binaries(models, "python")
    assert environment.selected_binaries(models, "cuda") == ("cf-ef2",)
    with pytest.raises(SystemExit):
        cli_options.parse_prediction_args(parser, [*flags, "--esm-model", "custom"])
    with pytest.raises(SystemExit):
        cli_options.parse_prediction_args(parser, ["--backend", "python", "--model", "ef2-fast",
                                                  "--esm-model", "biohub/ESMFold2"])


def test_python_esmfold2_uses_standard_jobs(tmp_path):
    from test_infer_cuda import make_runner
    from test_pair_batch import script_cif

    make_inputs(tmp_path)
    interpreter = tmp_path / "esm"
    make_runner(interpreter, script_cif() + '''
import json, sys
from pathlib import Path
import numpy as np
path = Path(sys.argv[-1])
request = json.loads(path.read_text())
assert request["embedding"]["model"] == "custom"
assert request["embedding"]["seed"] == 17 and request["loops"] == 3
assert request["cache"] == str(Path.cwd() / "cache")
item, = request["queries"]
assert item["seeds"] == [2, 5] and item["alignments"] == []
with Path("calls").open("a") as log:
    print(item["seeds"], file=log)
for seed in item["seeds"]:
    name = item["name"] + "_" + str(seed)
    d = path.parent / name
    d.mkdir()
    cif = fake_cif([{"sequence": seq} for seq in item["sequences"]])
    cif = cif.replace("Cartn_z", "Cartn_z\\n_atom_site.B_iso_or_equiv")
    (d / (name + ".cif")).write_text("\\n".join(line + " 90" if line.startswith("ATOM") else line for line in cif.splitlines())+"\\n")
    np.savez(d / ("pae_" + name + ".npz"), pae=[[0., 2.], [2., 0.]])
    np.savez(d / ("plddt_" + name + ".npz"), plddt=[0.9,0.9])
    (d / ("confidence_" + name + ".json")).write_text(json.dumps({"iptm":0.5,"ptm":0.8}))
''')
    args = ["run", "-q", "query.fa", "-t", "target.fa", "--model", "esmfold2", "--backend", "python",
            "--esm-python", str(interpreter), "--esm-model", "custom", "--embed-seed", "17", "--num-loops", "3",
            "--esm-cache-dir", "cache", "--seed", "2", "5", "--no-msa", "-o", "out"]
    for state in ("computed", "reused"):
        successful(tmp_path, *args)
        rows = read_table(tmp_path / "out/tasks.tsv")
        assert [r["seed"] for r in rows] == ["2", "5"]
        assert all(r["inference"] == state and r["ipsae"] and r["status"] == "ok" for r in rows)
    assert (tmp_path / "calls").read_text().splitlines() == ["[2, 5]"]
    case = tmp_path / "out/infer/esmfold2_seed-2"
    assert json.loads((case / "prediction.json").read_text())["parameters"]["loops"] == 3
    assert json.loads((case / "fold_confidences.json").read_text())["token_plddts"] == [90, 90]
    changed = run_cli(tmp_path, *args, "--num-loops", "4")
    assert changed.returncode == 1 and (case / "prediction.json").exists()
    invalid = run_cli(tmp_path, *args[:5], "--model", "af2", "--backend", "python", "--dry-run")
    assert invalid.returncode == 2 and "--backend python requires" in invalid.stderr
