import json
import shutil
import subprocess

import pytest

from scripts.bench import dockq_score, reference_files
from test_infer_cuda import make_runner, read_table, run_cli, serve_msa


def pdb_pair(chains=("X", "Y"), residues=(("ALA", "GLY", "LEU"), ("TYR", "SER", "LEU")), separation=3.6):
    lines = []
    for ci, (chain, names) in enumerate(zip(chains, residues)):
        for ri, name in enumerate(names, 1):
            for atom, dx, dy, dz in (("N", -0.8, 0.1, 0.2), ("CA", 0, 0, 0),
                                     ("C", 1.1, 0.3, 0.2), ("O", 1.4, 0.5, -0.4)):
                x = ri * 3.5 + dx
                y = ci * separation + dy + (ri % 2) * 0.3
                z = dz + ri * 0.1
                lines.append(f"ATOM  {len(lines)+1:5} {atom:4} {name:3} {chain}{ri:4}    "
                             f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 25.00           {atom[0]}\n")
        lines.append("TER\n")
    return "".join(lines) + "END\n"


@pytest.fixture
def dockq():
    binary = shutil.which("DockQ")
    if not binary or subprocess.run([binary, "--help"], capture_output=True).returncode:
        pytest.skip("requires the working DockQ 2 executable from the bench extra")
    return binary


def test_reference_files_keeps_same_stem_and_ignores_subdirectories(tmp_path):
    for name in ("x.PDB", "x.cif", "z.mmCIF", "notes.txt"):
        (tmp_path / name).touch()
    (tmp_path / "subdir").mkdir()
    assert [p.name for p in reference_files(tmp_path)] == ["x.PDB", "x.cif", "z.mmCIF"]
    with pytest.raises(ValueError, match="No PDB"):
        reference_files(tmp_path / "subdir")
    with pytest.raises(ValueError, match="Expected"):
        reference_files(tmp_path / "notes.txt")


def test_reference_uses_polymer_sequence_first_model_and_author_ids(tmp_path):
    gemmi = pytest.importorskip("gemmi")
    from scripts.bench_reference import extract_reference

    pdb = tmp_path / "ref.pdb"
    text = pdb_pair(residues=(("ALA", "MSE", "LEU"), ("TYR", "SER", "LEU")))
    pdb.write_text("SEQRES   1 X    4  ALA VAL MSE LEU\nSEQRES   1 Y    3  TYR SER LEU\n"
                   + "MODEL        1\n" + text.removesuffix("END\n") + "ENDMDL\n"
                   + "MODEL        2\n" + pdb_pair(("C", "D")).removesuffix("END\n") + "ENDMDL\nEND\n")
    ref, native = extract_reference(pdb, None)
    assert ref.sequences == ("AVML", "YSL")
    assert ref.chains == ("X", "Y") and ref.sources == ("polymer", "polymer")
    assert [r.name for r in native[0]["A"]] == ["ALA", "MET", "LEU"]
    structure = gemmi.read_structure(str(pdb))
    structure.setup_entities()
    structure[0]["X"].name = "long_X"
    cif = tmp_path / "ref.mmcif"
    structure.make_mmcif_document().write_file(str(cif))
    chosen, _ = extract_reference(cif, ["Y", "long_X"])
    assert chosen.chains == ("Y", "long_X") and chosen.sequences == ("YSL", "AVML")
    for bad in (["X", "Y"], ["Y", "Y"]):
        with pytest.raises(ValueError, match="author chain IDs"):
            extract_reference(cif, bad)
    # Some mmCIF writers store the full sequence only in _entity_poly.
    doc = gemmi.cif.read_file(str(cif))
    doc[0].find_values("_entity_poly_seq.entity_id").erase()
    doc.write_file(str(cif))
    assert extract_reference(cif, ["Y", "long_X"])[0].sequences == ("YSL", "AVML")

    pdb.write_text(pdb_pair(("X", "Y", "Z"), (("ALA", "GLY", "LEU"),) * 3))
    complete, coords = extract_reference(pdb, None)
    assert complete.chains == ("X", "Y", "Z") and complete.sequences == ("AGL",) * 3
    assert [chain.name for chain in coords[0]] == ["A", "B", "C"]
    assert extract_reference(pdb, ["Z", "X"])[0].chains == ("Z", "X")


def test_dockq_homomer_chain_swap_and_absent_interface(tmp_path, dockq):
    pytest.importorskip("gemmi")
    from scripts.bench_reference import extract_reference

    residues = (("GLY", "ALA", "SER"),) * 2
    pdb = tmp_path / "ref.pdb"
    pdb.write_text(pdb_pair(residues=residues))
    native = tmp_path / "native.cif"
    ref, selected = extract_reference(pdb, None)
    assert ref.sources == ("coordinates", "coordinates")
    selected.make_mmcif_document().write_file(str(native))
    swapped = tmp_path / "model.pdb"
    swapped.write_text(pdb_pair(("B", "A"), residues))
    with (tmp_path / "dockq.log").open("w") as log:
        score, interfaces = dockq_score(dockq, swapped, native, ref, log)
        assert score["DockQ"] == pytest.approx(1)
        assert len(interfaces) == 1 and interfaces[0]["DockQ"] == score["DockQ"]
        assert (score["model_chain1"], score["model_chain2"]) == ("B", "A")
        pdb.write_text(pdb_pair(residues=residues, separation=80))
        _, apart = extract_reference(pdb, None)
        apart.make_mmcif_document().write_file(str(native))
        with pytest.raises(ValueError, match="interfaces"):
            dockq_score(dockq, swapped, native, ref, log)


def test_batch_cli_reuses_msa_and_isolates_failed_jobs(tmp_path, monkeypatch, dockq):
    gemmi = pytest.importorskip("gemmi")
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("STRUCTPPI_PROGRESS", "1")
    inputs = tmp_path / "refs"
    inputs.mkdir()
    source = inputs / "pair.pdb"
    source.write_text(pdb_pair())
    original = gemmi.read_structure(str(source))
    original.setup_entities()
    original.make_mmcif_document().write_file(str(inputs / "pair.cif"))
    (inputs / "bad.cif").write_text("malformed\n")
    model = tmp_path / "model.pdb"
    model.write_text(pdb_pair(("A", "B")))
    structure = gemmi.read_structure(str(model))
    structure.setup_entities()
    structure.assign_label_seq_id(force=True)
    structure.make_mmcif_document().write_file(str(model.with_suffix(".cif")))
    runner = '''
from pathlib import Path
import shutil
import sys

args = dict(v.split("=", 1) for v in sys.argv[1:])
seqs = args["--sequence"].split(":")
assert seqs == ["AGL", "YSL"]
assert [Path(p).read_text().splitlines()[1] for p in args["--a3m"].split(",")] == seqs
out = Path(args["--out"])
if out.suffix == ".cif" and args["--seeds"] == "22":
    sys.exit(8)
shutil.copyfile(Path(sys.argv[0]).with_name("model" + out.suffix), out)
import json
n = sum(map(len, seqs))
data = {"pae": [[1] * n] * n, "token_plddts": [90] * n,
        "token_chain_ids": [c for c, seq in zip("ABC", seqs) for _ in seq],
        "token_res_ids": [i + 1 for seq in seqs for i in range(len(seq))]}
out.with_name(out.stem + "_confidences.json").write_text(json.dumps(data))
out.with_name(out.stem + "_summary_confidences.json").write_text(json.dumps({"iptm": 0.8}))
'''
    for name in ("cf-af2", "cf-af3"):
        make_runner(tmp_path / name, runner)
    args = ("bench", "-i", "refs", "-o", "out", "--model", "af2", "--model", "boltz-2",
            "--seed", "11", "22", "--cuda-dir", ".", "--dockq-bin", dockq)
    with serve_msa() as server:
        result = run_cli(tmp_path, *args, "--msa-server", server.url)
        assert result.returncode == 1, result.stderr
        assert any("12/12" in line and "failed=6" in line for line in result.stderr.splitlines())
        assert sorted(server.submitted) == ["AGL", "YSL"]
        for log in ("bench", "msa", "infer", "dockq"):
            assert (tmp_path / "out" / f"{log}.log").is_file()
        rows = read_table(tmp_path / "out/bench.tsv")
        assert len(rows) == 12
        good = [row for row in rows if row["status"] == "ok"]
        assert len(good) == 6
        for row in good:
            assert float(row["DockQ"]) == pytest.approx(1)
            assert (row["chain1"], row["chain2"], row["model_chain1"], row["model_chain2"]) == ("X", "Y", "A", "B")
            assert (tmp_path / "out" / row["prediction"]).is_file()
        assert all(row["stage"] == "reference" and row["reason"] for row in rows if row["reference"] == "bad.cif")
        failures = [row for row in rows if row["stage"] == "infer"]
        assert len(failures) == 2 and all("exit code 8" in row["reason"] and not row["DockQ"] for row in failures)
        summary = read_table(tmp_path / "out/bench_summary.tsv")
        assert all(row["n_common"] == "0" and not row["mean_DockQ_common"] for row in summary)

        repeat = run_cli(tmp_path, "bench", "-i", "refs/pair.pdb", "-o", "out", "--model", "af2", "--seed", "11",
                         "--cuda-dir", ".", "--dockq-bin", dockq, "--msa-server", server.url)
        assert repeat.returncode == 0 and "Reused af2_seed-11" in repeat.stdout
        assert len(server.submitted) == 2
        assert read_table(tmp_path / "out/bench_summary.tsv")[0]["n_common"] == "1"

        source.write_text(pdb_pair(separation=80))
        rescored = run_cli(tmp_path, "bench", "-i", "refs/pair.pdb", "-o", "out", "--seed", "11",
                           "--cuda-dir", ".", "--dockq-bin", dockq, "--msa-server", server.url)
        assert rescored.returncode == 1 and "Reused af2_seed-11" in rescored.stdout
        assert any("1/1" in line and "reused=1" in line and "failed=" not in line for line in rescored.stderr.splitlines())
        row, = read_table(tmp_path / "out/bench.tsv")
        assert row["stage"] == "dockq" and row["status"] == "failed" and not row["DockQ"]
        assert "interfaces" in row["reason"]


def test_msa_failure_only_blocks_references_with_missing_chains(tmp_path, monkeypatch):
    pytest.importorskip("gemmi")
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(tmp_path / "runtime"))
    refs = tmp_path / "refs"
    refs.mkdir()
    (refs / "one.pdb").write_text(pdb_pair())
    (refs / "two.pdb").write_text(pdb_pair(residues=(("ALA", "GLY", "LEU"), ("SER", "VAL", "LEU"))))
    cache = tmp_path / "prior"
    cache.mkdir()
    (cache / "0.a3m").write_text(">cached\nYSL\n")
    make_runner(tmp_path / "DockQ", 'print("--json")\n')
    with serve_msa() as server:
        server.replacements["SVL"] = "AAA"
        run = run_cli(tmp_path, "bench", "-i", "refs", "-o", "out", "--msa-dir", "prior",
                      "--dockq-bin", str(tmp_path / "DockQ"), "--cuda-dir", "missing", "--msa-server", server.url)
        assert run.returncode == 1
        assert sorted(server.submitted) == ["AGL", "SVL"]
    one, two = read_table(tmp_path / "out/bench.tsv")
    assert one["stage"] == "infer" and "Cannot execute" in one["reason"]
    assert two["stage"] == "msa" and "No MSA for chain(s) Y" in two["reason"]
    assert len(list((tmp_path / "out/msa").rglob("0.a3m"))) == 2
    assert list(cache.iterdir()) == [cache / "0.a3m"]


def test_missing_dockq_fails_before_remote_msa(tmp_path, monkeypatch):
    pytest.importorskip("gemmi")
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(tmp_path / "runtime"))
    (tmp_path / "one.pdb").write_text(pdb_pair())
    with serve_msa() as server:
        run = run_cli(tmp_path, "bench", "-i", "one.pdb", "-o", "out", "--dockq-bin", "/no/such/DockQ",
                      "--msa-server", server.url)
        assert run.returncode == 1 and not server.requests
    row, = read_table(tmp_path / "out/bench.tsv")
    assert row["stage"] == "setup" and "DockQ executable not found" in row["reason"]


@pytest.mark.parametrize("broken_batch", [False, True])
def test_native_batch_predicts_whole_complexes_and_scores_native_interfaces(tmp_path, monkeypatch, dockq, broken_batch):
    gemmi = pytest.importorskip("gemmi")
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(tmp_path / "runtime"))
    refs = tmp_path / "refs"
    refs.mkdir()
    for authors, name in [(("X", "Y"), "a dimer"), (("P", "Q", "R"), "b trimer")]:
        polymer = (("ALA", "GLY", "LEU"), ("TYR", "SER", "LEU"), ("ALA", "GLY", "LEU"))[:len(authors)]
        reference = refs / f"{name}.pdb"
        reference.write_text(pdb_pair(authors, polymer))
        model = gemmi.read_structure(str(reference))
        for chain, canonical in zip(model[0], "ABC"):
            chain.name = canonical
        model.setup_entities()
        model.assign_label_seq_id(force=True)
        model.make_mmcif_document().write_file(str(tmp_path / f"model{len(authors)}.cif"))
    if broken_batch:
        (tmp_path / "break-batch").touch()
    make_runner(tmp_path / "cf-af3", '''
from pathlib import Path
import json
import shutil
import sys

if sys.argv[1:] == ["--help"]:
    print("--batch=<file>")
    sys.exit(0)
flags = dict(v.split("=", 1) for v in sys.argv[1:])
here = Path(sys.argv[0]).parent
batch = "--batch" in flags
if batch:
    jobs = []
    for line in Path(flags["--batch"]).read_text().splitlines():
        out, *fields = line.split()
        jobs.append((Path(out), dict(v.split("=", 1) for v in fields)))
else:
    jobs = [(Path(flags["--out"]), flags)]
chains = [f["--sequence"].split(":") for _, f in jobs]
with (here / "calls.jsonl").open("a") as log:
    print(json.dumps([batch, chains, flags["--seeds"]]), file=log)
for index, (out, fields) in enumerate(jobs):
    seqs = chains[index]
    assert [Path(a).read_text().splitlines()[1] for a in fields["--a3m"].split(",")] == seqs
    if batch and (here / "break-batch").exists():
        out.write_text("incomplete structure")
        sys.exit(7)
    shutil.copyfile(here / f"model{len(seqs)}.cif", out)
    import json
    n = sum(map(len, seqs))
    data = {"pae": [[1] * n] * n, "token_plddts": [90] * n,
            "token_chain_ids": [c for c, seq in zip("ABC", seqs) for _ in seq],
            "token_res_ids": [i + 1 for seq in seqs for i in range(len(seq))]}
    out.with_name(out.stem + "_confidences.json").write_text(json.dumps(data))
    out.with_name(out.stem + "_summary_confidences.json").write_text(json.dumps({"iptm": 0.8}))
''')
    with serve_msa() as server:
        run = run_cli(tmp_path, "bench", "-i", "refs", "-o", "out", "--model", "boltz-2", "--seed", "12",
                      "--cuda-dir", ".", "--dockq-bin", dockq, "--msa-server", server.url)
        assert run.returncode == 0, run.stdout + run.stderr
        assert sorted(server.submitted) == ["AGL", "YSL"]
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert calls[0] == [True, [["AGL", "YSL"], ["AGL", "YSL", "AGL"]], "12"]
    assert [call[0] for call in calls[1:]] == ([False, False] if broken_batch else [])
    dimer, trimer = read_table(tmp_path / "out/bench.tsv")
    assert {r["inference"] for r in (dimer, trimer)} == {"individual" if broken_batch else "native_batch"}
    assert json.loads(trimer["chains"]) == ["P", "Q", "R"]
    assert (dimer["n_interfaces"], trimer["n_interfaces"]) == ("1", "2")
    assert float(trimer["DockQ"]) == pytest.approx(1)
    assert trimer["iRMSD"] == ""
    interfaces = read_table(tmp_path / "out/bench_interfaces.tsv")
    trimer_interfaces = [row for row in interfaces if row["reference"] == "b trimer.pdb"]
    assert {frozenset((r["chain1"], r["chain2"])) for r in trimer_interfaces} == {frozenset("PQ"), frozenset("QR")}
    assert all(float(row["DockQ"]) == pytest.approx(1) for row in interfaces)
    assert all((tmp_path / "out" / row["prediction"]).is_file() for row in (dimer, trimer))


def test_simplefold2_dockq_for_multichain_reference(tmp_path, monkeypatch, dockq):
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(tmp_path / "runtime"))
    gemmi = pytest.importorskip("gemmi")
    residues = (("ALA", "GLY", "LEU"), ("TYR", "SER", "LEU"), ("GLY", "ALA", "SER"))
    ref = tmp_path / "ref.pdb"
    ref.write_text(pdb_pair(("X", "Y", "Z"), residues))
    prediction = tmp_path / "pred.pdb"
    prediction.write_text(pdb_pair(("A", "B", "C"), residues))
    structure = gemmi.read_structure(str(prediction))
    structure.setup_entities()
    structure.assign_label_seq_id(force=True)
    structure.make_mmcif_document().write_file(str(tmp_path / "pred.cif"))
    make_runner(tmp_path / "apple", '''
from pathlib import Path
import json, sys, shutil, numpy as np
def arg(name):
    return sys.argv[sys.argv.index(name) + 1]
assert arg("--msa-mode") == "single" and arg("--seeds") == "42"
for name, pair in json.loads(Path(arg("--input")).read_text())["queries"].items():
    assert [c["chain_ids"] for c in pair["chains"]] == [["A"], ["B"], ["C"]]
    assert [c["sequence"] for c in pair["chains"]] == ["AGL", "YSL", "GAS"]
    prefix = Path(arg("--out")) / name / "seed_42" / (name + "_seed_42")
    prefix.parent.mkdir(parents=True)
    shutil.copyfile(Path(sys.argv[0]).with_name("pred.cif"), str(prefix) + "_sample_0.cif")
    Path(str(prefix) + "_confidences.json").write_text(json.dumps({"iptm":0.85}))
    np.savez_compressed(str(prefix) + "_pae.npz", pae=np.ones((9,9)), token_chain_ids=list("AAABBBCCC"),
                        token_res_ids=[1,2,3]*3)
''')
    run = run_cli(tmp_path, "bench", "-i", "ref.pdb", "-o", "bench", "--model", "sf2", "--no-msa",
                  "--simplefold2-python", str(tmp_path / "apple"), "--dockq-bin", dockq)
    assert run.returncode == 0, run.stderr + (tmp_path / "bench/bench.tsv").read_text()
    row, = read_table(tmp_path / "bench/bench.tsv")
    assert row["model"] == "simplefold2" and row["n_chains"] == "3" and float(row["DockQ"]) == pytest.approx(1)
    assert (tmp_path / "bench" / row["prediction"]).is_file()
