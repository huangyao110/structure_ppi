import csv
import json
import os
import shutil
import subprocess
import sys
import tarfile
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Barrier, BrokenBarrierError, Thread
from types import SimpleNamespace
from urllib.parse import parse_qs

import pytest


ENTRYPOINT = Path(__file__).resolve().parents[1] / "main.py"


@pytest.fixture(autouse=True)
def isolated_msa_config(tmp_path, monkeypatch):
    # Never use the developer's real LAN service in CLI tests.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))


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
    first_residue = "GLY"
    cb = "ATOM      2  N   GLY A   1       0.000   0.000   0.000  1.00 90.00           C\\n" if runner == "cf-af2" else ""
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
summary = {"iptm": 0.8, "runner": runner, "checkpoint": flags["--model"], "arguments": flags}
if summary["runner"] == "cf-af3":
    summary["chain_pair_iptm"] = [[0, 0.8], [0.8, 0]]
out.with_name(out.stem + "_summary_confidences.json").write_text(json.dumps(summary))
'''


def run_cli(workdir, *args, entrypoint=ENTRYPOINT):
    return subprocess.run(
        [sys.executable, "-B", str(entrypoint), *args], cwd=workdir,
        capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )


def read_table(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def test_dry_run_counts_all_records_without_running_stages(tmp_path, msa_server):
    (tmp_path / "input.tsv").write_text("A V\nA C\nA G\nV V\nV C\nV G\n")
    args = ("run", "-i", "input.tsv", "--model", "af2", "--model", "boltz-2",
            "--seed", "1", "2", "3", "1", "--result-dir", "preview")
    preview = run_cli(tmp_path, *args, "--dry-run")
    assert preview.returncode == 0, preview.stderr
    assert "6 pairs, 4 unique sequences, 2 model(s), 3 seed(s) per model, 36 predictions" in preview.stdout
    assert not (tmp_path / "preview").exists() and not msa_server.submitted


def make_inputs(path):
    (path / "input.tsv").write_text("G\tG\n")
    (path / "query.fa").write_text(">query\nG\n")
    (path / "target.fa").write_text(">target\nG\n")


def make_runner(path, code):
    path.write_text(f"#!{sys.executable}\n" + code)
    path.chmod(0o755)


def test_doctor_runs_fresh_samples_with_shared_weights(tmp_path, monkeypatch, msa_server):
    from scripts import config, environment

    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(tmp_path / "runtime"))
    monkeypatch.setattr(config, "DOCTOR_SAMPLE_CHAINS", {"query": "G", "target": "G"})
    monkeypatch.setattr(environment, "gpu_information", lambda: (True, "ready", []))
    monkeypatch.setattr(environment, "cuda_driver", lambda: (True, "ready"))
    weights = tmp_path / "weights"
    results = tmp_path / "results"
    runner = tmp_path / "cf-af2"
    fake = '''if "--help" in sys.argv: sys.exit(0)\n'''
    fake += FAKE_CUDA + '''
cache = Path(flags["--weights-dir"])
cache.mkdir(exist_ok=True)
with (cache / "runs").open("a") as handle:
    handle.write("fold\\n")
'''
    make_runner(runner, "import sys\n" + fake)
    args = ["doctor", "--cuda-dir", str(tmp_path), "--weights-dir", str(weights), "--result-dir", str(results)]
    assert environment.main([*args, "--quick"]) == 0
    assert not results.exists() and not weights.exists()
    assert environment.main(args) == 0
    assert not msa_server.requests
    assert environment.main([*args, "--live-msa"]) == 0
    assert msa_server.submitted == ["G"]
    assert (weights / "runs").read_text().splitlines() == ["fold", "fold"]
    assert len(list(results.glob("*/infer/af2m/fold.cif"))) == 2
    assert len(list(results.glob("*/score/scores.csv"))) == 2

    make_runner(runner, 'import sys\nsys.exit(0 if "--help" in sys.argv else 9)\n')
    with pytest.raises(SystemExit) as failure:
        environment.main(args)
    assert failure.value.code == 1
    assert any("Status: FAILED" in log.read_text() for log in results.glob("*/infer.log"))


def test_cuda_models_share_an_ipsae_compatible_output(tmp_path):
    import pandas as pd
    from scripts import config

    make_inputs(tmp_path)
    make_runner(tmp_path / "cf-af2", FAKE_CUDA)
    make_runner(tmp_path / "cf-af3", FAKE_CUDA)
    make_runner(tmp_path / "cf-ef2", FAKE_CUDA)
    from test_bench_pairs import apple_backend
    apple_backend(tmp_path)
    alignment = tmp_path / "msa, cache" / "entry" / "0.a3m"
    alignment.parent.mkdir(parents=True)
    alignment.write_text(">query\nG\n")

    run = run_cli(
        tmp_path, "infer", "-i", "input.tsv", "--model", "all",
        "--cuda-dir", ".", "-a3m", "msa, cache", "-o", "confidences results",
        "--simplefold2-python", str(tmp_path / "apple"),
    )
    assert run.returncode == 0, run.stderr
    output = tmp_path / "confidences results"
    expected = {
        "protenix-v2": ("cf-af3", "protenix2"),
        "protenix-mini": ("cf-af3", "protenix_mini"),
        "opendde-v2": ("cf-af3", "opendde_v2"),
        "mol-1": ("cf-af3", "mol1"),
        "af2": ("cf-af2", "model_1_ptm"),
        "af2m": ("cf-af2", "model_1_multimer_v3"),
        "esmfold2": ("cf-ef2", "ef2"),
        "esmfold2.1": ("cf-ef2", "ef2.1"),
        "esmfold2-fast": ("cf-ef2", "ef2-fast"),
        "esmfold2.1-fast": ("cf-ef2", "ef2.1-fast"),
        "boltz-2": ("cf-af3", "boltz2"),
    }
    assert {path.name for path in output.iterdir()} == set(expected) | {"simplefold2"} == set(config.MODELS)
    sf = output / "simplefold2"
    assert json.loads((sf / "prediction.json").read_text())["parameters"] == {"seed": 42}
    assert json.loads((sf / "fold_summary_confidences.json").read_text())["mean_plddt"] == 90
    assert json.loads((sf / "fold_confidences.json").read_text())["token_chain_ids"] == ["A", "B"]
    for model, (binary, checkpoint) in expected.items():
        summary = json.loads((output / model / "fold_summary_confidences.json").read_text())
        assert (summary["runner"], summary["checkpoint"]) == (binary, checkpoint)
        manifest = json.loads((output / model / "prediction.json").read_text())
        assert ("--a3m" in summary["arguments"]) == (not model.endswith("-fast"))
        assert len(manifest["alignments"]) == (0 if model.endswith("-fast") else 2)
        assert manifest["parameters"] == config.MODELS[model].inference_defaults
        for key, value in manifest["parameters"].items():
            flag = "seeds" if binary == "cf-af3" and key == "seed" else key
            assert summary["arguments"][f"--{flag}"] == str(value)

    old_scores = output / "af2" / "fold_10_10.txt"
    old_scores.write_text("\nType ipSAE pDockQ\nmax 0.99 0.99\n")
    scores = tmp_path / "scores.csv"
    run = run_cli(tmp_path, "ipsae", "-i", str(output), "-o", str(scores))
    assert run.returncode == 0, run.stderr
    result = pd.read_csv(scores, index_col=0)
    assert set(result.index) == set(config.MODELS)
    assert result["iptm"].eq(0.8).all()
    assert result["ipsae_error"].isna().all(), result["ipsae_error"]
    assert result["ipsae"].notna().all()
    assert result.loc["af2", "ipsae"] != 0.99
    assert result["pdcokq"].eq(result["pdockq"]).all()
    assert result["pdockq"].eq(result.loc["boltz-2", "pdockq"]).all()
    assert result["pdockq2"].gt(0).all()
    assert result["ccc"].eq(1).all()
    lis = 1 - (3 + 4) / (2 * 12)
    assert result["lis"].to_list() == pytest.approx([lis] * len(config.MODELS), abs=5e-5)
    for column in ("clis", "ilis"):
        assert result[column].to_list() == pytest.approx([lis] * len(config.MODELS), abs=5e-7)
    d0 = 1.24 * (19 - 15) ** (1 / 3) - 1.8
    reactifptm = 1 / (1 + (3 / d0) ** 2)
    assert result["reactifptm"].to_list() == pytest.approx([reactifptm] * len(config.MODELS), abs=5e-7)


def test_failed_run_leaves_no_result_and_can_be_retried(tmp_path):
    make_inputs(tmp_path)
    binary = tmp_path / "cf-af3"
    make_runner(binary, "from pathlib import Path\nPath('result/fold.cif').write_text('partial')\nraise SystemExit(7)\n")
    make_runner(tmp_path / "cf-ef2", FAKE_CUDA)
    args = ("infer", "--no-msa", "-i", "input.tsv", "--model", "mol-1", "--cuda-dir", ".", "-o", "out")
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


@contextmanager
def serve_msa():
    state = SimpleNamespace(submitted=[], requests=[], replacements={}, fail=False, auth=None, barrier=None, pending=False,
                            authorizations=[],
                            submission_error=None, stall=False, direct_requests=[], direct_response=None)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            state.requests.append(self.path)
            if not self.authorized():
                return
            body = self.rfile.read(int(self.headers["Content-Length"])).decode()
            if self.path == "/api/msa/a3m":
                query = json.loads(body)
                state.direct_requests.append((self.headers.get("Content-Type"), self.headers.get("Authorization"),
                                              query))
                if state.fail:
                    self.send_error(503)
                    return
                if self.synchronized():
                    response = state.direct_response
                    self.reply(response if response is not None else f">101\n{query['sequence']}\n".encode())
                return
            form = parse_qs(body)
            if self.path != "/api/ticket/msa" or form.get("mode") != ["env"] or "q" not in form:
                self.send_error(400)
                return
            if state.submission_error:
                self.reply(json.dumps({"msg": state.submission_error}).encode(), status=403)
                return
            sequence = form["q"][0].splitlines()[1]
            state.submitted.append(sequence)
            if state.fail:
                self.send_error(503)
                return
            if not self.synchronized():
                return
            status = "PENDING" if state.pending or state.stall else "COMPLETE"
            self.reply(json.dumps({"id": sequence, "status": status}).encode())

        def do_GET(self):
            state.requests.append(self.path)
            if not self.authorized():
                return
            if self.path.startswith("/api/ticket/"):
                self.reply(b'{"status": "PENDING"}' if state.stall else b'{"status": "COMPLETE"}')
                return
            if not self.path.startswith("/api/result/download/"):
                self.send_error(404)
                return
            sequence = self.path.rsplit("/", 1)[1]
            alignment = f">101\n{state.replacements.get(sequence, sequence)}\n".encode()
            archive = BytesIO()
            with tarfile.open(fileobj=archive, mode="w:gz") as output:
                file = tarfile.TarInfo("./0.a3m")
                file.size = len(alignment)
                output.addfile(file, BytesIO(alignment))
            self.reply(archive.getvalue())

        def synchronized(self):
            try:
                if state.barrier is not None:
                    state.barrier.wait()
                return True
            except BrokenBarrierError:
                self.send_error(503)
                return False

        def authorized(self):
            state.authorizations.append(self.headers.get("Authorization"))
            if state.auth is None or self.headers.get("Authorization") == state.auth:
                return True
            self.send_error(401)
            return False

        def reply(self, content, status=200):
            self.send_response(status)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        state.url = f"http://127.0.0.1:{server.server_port}/api"
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield state
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def msa_server(monkeypatch):
    from scripts import config

    monkeypatch.delenv(config.MSA_USERNAME_ENV, raising=False)
    monkeypatch.delenv(config.MSA_PASSWORD_ENV, raising=False)
    with serve_msa() as server:
        monkeypatch.setenv(config.MSA_SERVER_ENV, server.url)
        yield server


@pytest.fixture
def local_msa_server(msa_server, monkeypatch):
    from scripts import config

    monkeypatch.delenv(config.MSA_SERVER_ENV)
    folder = Path(os.environ["XDG_CONFIG_HOME"]) / "structppi"
    folder.mkdir(parents=True)
    (folder / "msa.toml").write_text(f'url = "{msa_server.url}/"\n')
    msa_server.direct_response = b">101\nAG\n>hit\nA-\n"
    return msa_server


def test_bench_default_fetches_one_alignment_for_all_msa_models(tmp_path, local_msa_server):
    from scripts import config
    from test_bench_pairs import apple_backend

    (tmp_path / "data.tsv").write_text("G G 1\nG G 0\n")
    local_msa_server.direct_response = b">101\nG\n>hit\nA\n"
    for name in ("cf-af2", "cf-ef2", "cf-af3"):
        make_runner(tmp_path / name, FAKE_CUDA + '\nassert ("--a3m" in flags) != flags["--model"].endswith("-fast")\n')
    apple_backend(tmp_path)
    args = ("bench", "pairs", "-i", "data.tsv", "-o", "out", "--model", "all", "--cuda-dir", ".",
            "--simplefold2-python", str(tmp_path / "apple"))
    first = run_cli(tmp_path, *args)
    assert first.returncode == 0, first.stdout + first.stderr
    root = tmp_path / "out"
    files = list((root / "msa").rglob("0.a3m"))
    assert len(files) == 1 and files[0].read_bytes() == local_msa_server.direct_response
    manifests = [json.loads(p.read_text()) for p in root.rglob("prediction.json")]
    assert {m["model"] for m in manifests} == set(config.MODELS)
    common = next(m["alignments"] for m in manifests if m["model"] == "af2")
    assert len(common) == 2
    assert all(m["alignments"] == ([] if m["model"].endswith("-fast") else common) for m in manifests)
    assert run_cli(tmp_path, *args, "--msa-offline").returncode == 0
    assert all(row["inference"] == "reused" for row in read_table(root / "bench_tasks.tsv"))
    assert run_cli(tmp_path, *args, "--no-msa").returncode != 0
    assert local_msa_server.requests == ["/api/msa/a3m"]


def test_screen_default_imports_hits_and_refines_with_the_same_files(tmp_path, local_msa_server):
    from test_pair_batch import setup_batch

    for seq in ("A", "C"):
        path = tmp_path / "shared" / seq / "0.a3m"
        path.parent.mkdir(parents=True)
        path.write_text(f">query\n{seq}\n>hit\nG\n")
    args = ("screen", *setup_batch(tmp_path), "--model", "boltz-2", "--top-k", "1",
            "--refine-model", "mol-1", "opendde-v2", "--msa-dir", "shared")
    root = tmp_path / "out"
    offline = run_cli(tmp_path, *args, "--msa-offline")
    assert offline.returncode != 0 and "MSA failed" in offline.stderr
    assert not local_msa_server.requests and not (root / "ranking").exists()
    local_msa_server.fail = True
    failed = run_cli(tmp_path, *args)
    assert failed.returncode != 0 and "MSA failed" in failed.stderr
    assert not (root / "selected").exists() and not (root / "screen.tsv").exists()
    local_msa_server.fail = False
    local_msa_server.direct_response = b">101\nG\n>hit\nA\n"
    result = run_cli(tmp_path, *args)
    assert not result.returncode, result.stdout + result.stderr
    assert len(list((root / "msa").rglob("0.a3m"))) == 3
    assert len(list((tmp_path / "shared").rglob("0.a3m"))) == 2
    row = next(r for r in read_table(root / "screen.tsv") if r["selected"] == "1")
    initial = json.loads((root / row["structure"]).with_name("prediction.json").read_text())
    refined = list((root / "selected").rglob("prediction.json"))
    assert len(refined) == 2 and len(initial["alignments"]) == 2
    assert all(json.loads(p.read_text())["alignments"] == initial["alignments"] for p in refined)
    assert run_cli(tmp_path, *args, "--msa-offline").returncode == 0
    (tmp_path / "input.tsv").write_text("T A\nT A\nT C\n")
    changed = run_cli(tmp_path, *args)
    assert changed.returncode and "settings changed" in changed.stderr
    assert [entry[2]["sequence"] for entry in local_msa_server.direct_requests] == ["G", "G"]


@pytest.mark.parametrize("output,cache", [("case/infer", "case/msa"), ("out", "out/msa")])
def test_direct_infer_requires_existing_msa_unless_explicitly_disabled(tmp_path, local_msa_server, output, cache):
    make_inputs(tmp_path)
    make_runner(tmp_path / "cf-af2", FAKE_CUDA)
    args = ("infer", "-i", "input.tsv", "--cuda-dir", ".", "--model", "af2")
    result = run_cli(tmp_path, *args, "-o", output)
    assert result.returncode and "--msa-dir" in result.stderr and "--no-msa" in result.stderr
    path = tmp_path / cache / "entry/0.a3m"
    path.parent.mkdir(parents=True)
    path.write_text(">q\nG\n>hit\nA\n")
    result = run_cli(tmp_path, *args, "-o", output)
    assert not result.returncode, result.stderr
    assert len(json.loads((tmp_path / output / "af2/prediction.json").read_text())["alignments"]) == 2
    single = run_cli(tmp_path, *args, "--no-msa", "-o", "single")
    assert not single.returncode and not local_msa_server.requests
    assert json.loads((tmp_path / "single/af2/prediction.json").read_text())["alignments"] == []


def test_local_msa_direct_request_and_cache(tmp_path, monkeypatch, local_msa_server):
    from scripts import config, msa_client

    server = local_msa_server
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")
    monkeypatch.setenv("NO_PROXY", "")
    monkeypatch.setenv(config.MSA_USERNAME_ENV, "test")
    monkeypatch.setenv(config.MSA_PASSWORD_ENV, "test")
    assert msa_client.server_urls() == (server.url,)
    (tmp_path / "input.fa").write_text(">private-name\nAG\n>other\nAG\n")
    args = ("msa", "-i", "input.fa", "--result-dir", "result")
    result = run_cli(tmp_path, *args)
    assert result.returncode == 0, result.stdout + result.stderr
    output, = (tmp_path / "result/msa").rglob("0.a3m")
    assert output.read_bytes() == server.direct_response
    assert server.direct_requests == [("application/json", None, {"sequence": "AG", "name": "101"})]
    assert run_cli(tmp_path, *args, "--msa-offline").returncode == 0
    assert run_cli(tmp_path, *args).returncode == 0
    assert server.requests == ["/api/msa/a3m"]


@pytest.mark.parametrize("bad_result", [None, b">wrong\nCA\n", b">101\nAG\n>bad\nA\n"])
def test_local_msa_failure_never_falls_back(tmp_path, monkeypatch, local_msa_server, bad_result):
    from scripts import config, msa

    server = local_msa_server
    server.fail = bad_result is None
    server.direct_response = bad_result
    monkeypatch.setattr(config, "MSA_SERVER_URL", server.url + "/public")
    monkeypatch.setattr(config, "MSA_FALLBACK_URL", server.url + "/fallback")
    with pytest.raises(RuntimeError, match="MSA failed"):
        msa.ensure_alignments([("input", "AG")], tmp_path / "msa", timeout=5)
    assert server.requests == ["/api/msa/a3m"]
    assert not list((tmp_path / "msa").rglob("0.a3m"))


def test_local_msa_override_and_invalid_settings(tmp_path, monkeypatch, local_msa_server):
    from scripts import config, msa_client

    monkeypatch.setenv(config.MSA_SERVER_ENV, config.DEEPFOLD_MSA_URL)
    assert msa_client.server_urls() == (config.DEEPFOLD_MSA_URL,)
    msa_client.fetch_alignment("AG", tmp_path / "0.a3m", timeout=5, url=local_msa_server.url)
    assert local_msa_server.requests == ["/api/msa/a3m"]
    monkeypatch.delenv(config.MSA_SERVER_ENV)
    (tmp_path / "config/structppi/msa.toml").write_text('url = ""\n')
    with pytest.raises(ValueError, match="missing local MSA server url"):
        msa_client.server_urls()


@pytest.mark.parametrize("compression", ["w:gz", "w"])
def test_unpack_colabfold_databases(tmp_path, compression):
    from scripts import config, msa_client

    archive = BytesIO()
    with tarfile.open(fileobj=archive, mode=compression) as tar:
        for name, data in [
            (config.MSA_DATABASE_FILES[1], b">101\nAG\n>shared\n-G\n>env\nAkG\n\x00"),
            (config.MSA_DATABASE_FILES[0], b">101\nAG\n>shared\n-G\n>uni\nAA\n\x00"),
        ]:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, BytesIO(data))
    archive.seek(0)
    result = tmp_path / "result.a3m"
    msa_client.unpack_alignment(archive, result, "AG")
    assert result.read_bytes() == b">101\nAG\n>shared\n-G\n>uni\nAA\n>env\nAkG\n"


@pytest.mark.parametrize("failure", ["http", "timeout", "invalid", "both_fail", "success"])
def test_default_msa_failover_per_sequence(tmp_path, monkeypatch, msa_server, failure):
    from scripts import config, msa

    monkeypatch.delenv(config.MSA_SERVER_ENV)
    monkeypatch.setattr(config, "MSA_SERVER_URL", msa_server.url)
    msa_server.fail = failure in ("http", "both_fail")
    msa_server.stall = failure == "timeout"
    if failure == "invalid":
        msa_server.replacements["G"] = "V"
    with serve_msa() as backup:
        monkeypatch.setattr(config, "MSA_FALLBACK_URL", backup.url)
        backup.fail = failure == "both_fail"
        cache = tmp_path / "msa"
        options = dict(n_cpu=1, timeout=2 if failure == "timeout" else 10)
        if backup.fail:
            with pytest.raises(RuntimeError, match="MSA failed"):
                msa.ensure_alignments([("query", "G")], cache, **options)
            assert not list(cache.rglob("0.a3m"))
        else:
            found = msa.ensure_alignments([("query", "G")], cache, **options)
            assert found["G"].read_text().splitlines()[1] == "G"
            assert msa.ensure_alignments([("query", "G")], cache, **options) == found
        assert msa_server.submitted == ["G"]
        assert backup.submitted == ([] if failure == "success" else ["G"])


def test_msa_public_services_ignore_private_credentials(monkeypatch):
    from scripts import config, msa_client

    monkeypatch.delenv(config.MSA_SERVER_ENV, raising=False)
    monkeypatch.setenv(config.MSA_USERNAME_ENV, "test")
    monkeypatch.setenv(config.MSA_PASSWORD_ENV, "test")
    assert msa_client.server_urls() == (config.COLABFOLD_MSA_URL, config.DEEPFOLD_MSA_URL)
    assert all(msa_client.server_settings(url)[1] is None for url in msa_client.server_urls())
    private = "https://msa.example.org/api"
    monkeypatch.setenv(config.MSA_SERVER_ENV, private)
    assert msa_client.server_urls() == (private,)
    assert msa_client.server_urls(config.DEEPFOLD_MSA_URL) == (config.DEEPFOLD_MSA_URL,)


def test_run_generates_a3m_via_http_without_protenix(tmp_path, monkeypatch, msa_server):
    from scripts import config

    msa_server.auth = "Basic dGVzdDp0ZXN0"
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(tmp_path / "runtime"))
    make_inputs(tmp_path)
    make_runner(tmp_path / "cf-af2", FAKE_CUDA)
    args = ("-i", "input.tsv", "--result-dir", "direct-http")
    denied = run_cli(tmp_path, "msa", *args)
    assert denied.returncode == 1
    assert "HTTP 401" in denied.stdout
    assert not list((tmp_path / "direct-http/msa").rglob("0.a3m"))

    monkeypatch.setenv(config.MSA_USERNAME_ENV, "test")
    monkeypatch.setenv(config.MSA_PASSWORD_ENV, "test")
    result = run_cli(tmp_path, "run", *args, "--model", "af2", "--cuda-dir", ".")
    assert result.returncode == 0, result.stdout + result.stderr
    root = tmp_path / "direct-http"
    assert msa_server.requests == ["/api/ticket/msa", "/api/ticket/msa", "/api/result/download/G"]
    assert len(list((root / "msa").rglob("0.a3m"))) == 1
    assert (root / "score/scores.csv").is_file()


def test_msa_reports_closed_submissions_in_stage_log(tmp_path, msa_server):
    make_inputs(tmp_path)
    msa_server.submission_error = "New MSA submissions are closed."
    result = run_cli(tmp_path, "msa", "-i", "query.fa", "--result-dir", "live")
    assert result.returncode == 1
    expected = "HTTP 403: New MSA submissions are closed."
    assert expected in result.stdout
    log = (tmp_path / "live/msa.log").read_text()
    assert expected in log and "configure authorized credentials" not in log
    assert msa_server.requests == ["/api/ticket/msa"]
    assert not list((tmp_path / "live/msa").rglob("0.a3m"))


def test_msa_processes_two_independent_requests_concurrently(tmp_path, msa_server):
    msa_server.barrier = Barrier(2, timeout=5)
    (tmp_path / "query.fa").write_text(">query\nG\n")
    (tmp_path / "target.fa").write_text(">target\nV\n")
    result = run_cli(tmp_path, "msa", "-i", "query.fa", "target.fa", "-n", "2", "--result-dir", "pair")
    assert result.returncode == 0, result.stdout + result.stderr
    assert sorted(msa_server.submitted) == ["G", "V"]
    assert "2 concurrent jobs" in (tmp_path / "pair/msa.log").read_text()


def test_msa_combines_files_and_directories_into_one_reusable_cache(tmp_path, msa_server):
    (tmp_path / "query.fa").write_text(">first\nG\n>second\nV\n")
    folder = tmp_path / "inputs"
    folder.mkdir()
    (folder / "target.csv").write_text("id,sequence\nshared,g\nthird,A\nfourth,C\n")
    args = ("msa", "-i", "query.fa", "inputs", "--result-dir", "result")
    result = run_cli(tmp_path, *args)
    assert result.returncode == 0, result.stdout + result.stderr
    assert sorted(msa_server.submitted) == ["A", "C", "G", "V"]
    cache = tmp_path / "result/msa"
    assert len(list(cache.rglob("0.a3m"))) == 4
    log = (tmp_path / "result/msa.log").read_text()
    shared = next(p for p in cache.rglob("0.a3m") if p.read_text().splitlines()[1] == "G")
    assert f"query.fa first -> {shared}" in log
    assert f"inputs/target.csv shared -> {shared}" in log
    retry = run_cli(tmp_path, "msa", "-i", "inputs", "-i", "query.fa", "--result-dir", "result",
                    "--msa-server", "http://127.0.0.1:1/api")
    assert retry.returncode == 0, retry.stdout + retry.stderr


def test_msa_checks_ticket_until_ready(tmp_path, monkeypatch, msa_server):
    from scripts import config, msa_client

    msa_server.pending = True
    monkeypatch.setattr(config, "MSA_POLL_SECONDS", 0)
    output = tmp_path / "0.a3m"
    msa_client.fetch_alignment("G", output, timeout=5)
    assert msa_server.requests == ["/api/ticket/msa", "/api/ticket/G", "/api/result/download/G"]
    assert output.read_text().splitlines()[1] == "G"


def test_run_uses_project_config_for_backend_and_output_layout(tmp_path, monkeypatch, msa_server):
    import pandas as pd

    checkout = tmp_path / "project"
    scripts = checkout / "scripts"
    scripts.mkdir(parents=True)
    entrypoint = checkout / "main.py"
    shutil.copyfile(ENTRYPOINT, entrypoint)
    names = ("__init__", "config", "cli_options", "utils", "environment", "crop_tools", "pair_inputs", "msa", "msa_cache", "msa_client",
             "workflow", "run_report", "progress", "infer_cuda", "simplefold2_runner", "managed_tools", "sf2_native",
             "esmfold2_runner", "ef2_worker", "localfold_worker", "prediction_io", "gpu_schedule", "gpu_profile", "calc_ipsae", "ipsae")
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
MODELS["af2"].inference_defaults.update(seed=19, recycles=2)
'''.replace("https://msa.example.invalid/api", msa_server.url))
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(tmp_path / "runtime"))
    monkeypatch.delenv("MMSEQS_SERVICE_HOST_URL", raising=False)
    make_inputs(tmp_path)
    make_runner(tmp_path / "cf-af2", FAKE_CUDA + 'assert Path(flags["--weights-dir"]).name == "configured-weights"\n')

    result = run_cli(
        tmp_path, "run", "-i", "input.tsv", "--model", "af2",
        "--cuda-dir", ".", "--result-dir", "configured", entrypoint=entrypoint,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    root = tmp_path / "configured"
    assert (root / "inputs.json").is_file()
    assert (root / "step-msa.log").is_file()
    assert len(list((root / "alignments/cache").rglob("alignment.a3m"))) == 1
    assert (root / "models/af2/structure.cif").is_file()
    actual = json.loads((root / "models/af2/structure_summary_confidences.json").read_text())["arguments"]
    assert (actual["--seed"], actual["--recycles"]) == ("19", "2")
    log = (root / "step-infer.log").read_text()
    assert '"seed": 19' in log and '"recycles": 2' in log
    scores = pd.read_csv(root / "metrics/summary.csv", index_col=0)
    assert scores.loc["af2", "seed"] == 19
    assert scores.loc["af2", "pae_cutoff"] == 9.5


def test_msa_outputs_alignments_for_both_query_and_target(tmp_path, msa_server):
    from scripts.infer_cuda import find_alignments

    (tmp_path / "query.fa").write_text(">query_a\nG\n>shared_query\nA\n")
    (tmp_path / "target.fa").write_text(">target_b\nV\n>shared_target\nA\n")
    result = run_cli(
        tmp_path, "msa", "-q", "query.fa", "-t", "target.fa",
        "--result-dir", "paired",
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


def test_msa_and_infer_share_validated_cache_lookup(tmp_path, msa_server):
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

    args = ("msa", "-q", "query.fa", "-t", "target.fa", "--result-dir", "pair")
    result = run_cli(tmp_path, *args)
    assert msa_server.submitted == ["V"]
    assert result.returncode == 0, result.stdout + result.stderr
    assert "MSA cache: 1 reused, 1 missing" in (root / "msa.log").read_text()
    index = read_hash_dir_map(cache)
    assert index[md5_str("G")] == cache / "legacy"
    assert index[md5_str("A")] == cache / "stale"

    write_hash_dir_map(cache / "hash_dir_map.tsv", stale_index)
    assert find_alignments(cache, ("G", "V")) == [cache / "legacy/0.a3m", index[md5_str("V")] / "0.a3m"]
    reuse = run_cli(tmp_path, *args, "--msa-server", "http://127.0.0.1:1/api")
    assert reuse.returncode == 0, reuse.stdout + reuse.stderr
    assert "MSA cache: 2 reused, 0 missing" in (root / "msa.log").read_text()


def test_msa_publishes_only_valid_outputs_and_identifies_missing_chain(tmp_path, msa_server):
    from scripts.utils import md5_str, read_hash_dir_map

    (tmp_path / "query.fa").write_text(">query\nG\n")
    (tmp_path / "target.fa").write_text(">target\nV\n")
    msa_server.replacements["V"] = "G"
    result = run_cli(
        tmp_path, "msa", "-q", "query.fa", "-t", "target.fa",
        "--result-dir", "pair",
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
    if stage == "msa":
        assert "--input" in result.stdout
        assert "--query" not in result.stdout and "--target" not in result.stdout
    assert not (tmp_path / "help-only").exists()


def test_direct_msa_resolves_relative_paths_and_reports_missing_input(tmp_path, msa_server):
    make_inputs(tmp_path)
    args = ("msa", "-o", "msa-output")
    result = run_cli(tmp_path, *args, "-q", "query.fa", "-t", "target.fa")
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(list((tmp_path / "msa-output").rglob("0.a3m"))) == 1

    missing = run_cli(tmp_path, *args, "-i", "missing.fa")
    assert missing.returncode != 0
    assert "missing.fa" in missing.stderr


def test_result_directory_rejects_a_changed_pair(tmp_path, msa_server):
    make_inputs(tmp_path)
    (tmp_path / "alternate.fa").write_text(">other_target\nA\n")
    msa = ("--msa-server", msa_server.url)
    infer = ("--model", "af2", "--cuda-dir", ".")
    path = ("--result-dir", "pair", "-q", "query.fa")
    initial = run_cli(tmp_path, "msa", *path, "-t", "target.fa", *msa)
    assert initial.returncode == 0, initial.stdout + initial.stderr

    for stage, options in (("msa", msa), ("infer", infer), ("run", (*msa, *infer))):
        (tmp_path / "changed.tsv").write_text("G A\n")
        source = (*path, "-t", "alternate.fa") if stage == "msa" else ("--result-dir", "pair", "-i", "changed.tsv")
        changed = run_cli(tmp_path, stage, *source, *options)
        assert changed.returncode != 0
        assert "Input changed" in changed.stdout + changed.stderr
        assert ": target. Use a new --result-dir" in changed.stdout + changed.stderr
    assert not (tmp_path / "pair/infer").exists()
    assert len(list((tmp_path / "pair/msa").rglob("0.a3m"))) == 1


def test_run_scores_partial_results_and_reuses_completed_predictions(tmp_path, msa_server):
    import pandas as pd

    make_inputs(tmp_path)
    make_runner(tmp_path / "cf-af2", FAKE_CUDA)
    binary = tmp_path / "cf-af3"
    make_runner(binary, "raise SystemExit(17)\n")
    args = (
        "run", "-i", "input.tsv",
        "--cuda-dir", ".", "--model", "af2", "--model", "boltz-2", "--result-dir", "resumable",
    )
    first = run_cli(tmp_path, *args)
    assert first.returncode == 1
    assert "infer: boltz-2: CUDA runner exit code 17" in first.stdout
    assert "[infer] PARTIAL" in first.stdout
    root = tmp_path / "resumable"
    scores_csv = root / "score/scores.csv"
    assert list(pd.read_csv(scores_csv, index_col=0).index) == ["af2"]
    summary, = read_table(root / "summary.tsv")
    assert (summary["planned"], summary["completed"], summary["failed"]) == ("2", "1", "1")
    assert (summary["af2.structure"], summary["boltz-2.n"]) == ("infer/af2/fold.cif", "0")
    tasks = {row["model"]: row for row in read_table(root / "tasks.tsv")}
    assert tasks["af2"]["status"] == "ok" and tasks["boltz-2"]["stage"] == "infer"
    assert "exit code 17" in tasks["boltz-2"]["reason"]
    initial_structure = root / "infer/af2/fold.cif"
    original_mtime = initial_structure.stat().st_mtime_ns

    make_runner(binary, FAKE_CUDA)
    second = run_cli(tmp_path, *args)
    assert second.returncode == 0, second.stdout + second.stderr
    assert "Reused af2" in second.stdout and "Running boltz-2" in second.stdout
    assert initial_structure.stat().st_mtime_ns == original_mtime
    assert set(pd.read_csv(scores_csv, index_col=0).index) == {"af2", "boltz-2"}
    assert [row["inference"] for row in read_table(root / "tasks.tsv")] == ["reused", "computed"]
    assert read_table(root / "summary.tsv")[0]["completed"] == "2"

    changed = run_cli(tmp_path, *args, "--weights-dir", "different-weights")
    assert changed.returncode == 1
    assert "without a matching completed prediction" in changed.stdout
    assert "[score] SKIPPED" in changed.stdout
    assert read_table(root / "summary.tsv")[0]["completed"] == "0"
    assert initial_structure.stat().st_mtime_ns == original_mtime


def test_seed_replicates_share_msa_and_resume_independently(tmp_path, msa_server):
    import pandas as pd

    make_inputs(tmp_path)
    make_runner(tmp_path / "cf-af2", FAKE_CUDA)
    make_runner(tmp_path / "cf-af3", FAKE_CUDA)
    args = ("-i", "input.tsv", "--model", "af2", "--model", "mol-1",
            "--cuda-dir", ".", "--result-dir", "seeds")
    run = run_cli(tmp_path, "run", *args, "--seed", "1", "2", "--seed", "1")
    assert run.returncode == 0, run.stdout + run.stderr
    assert msa_server.submitted == ["G"]
    root = tmp_path / "seeds"
    scores = pd.read_csv(root / "score/scores.csv", index_col=0)
    assert set(zip(scores.model, scores.seed)) == {("af2", 1), ("af2", 2), ("mol-1", 1), ("mol-1", 2)}
    log = (root / "infer.log").read_text()
    for label, row in scores.iterrows():
        output = root / "infer" / label
        prediction = json.loads((output / "prediction.json").read_text())
        actual = json.loads((output / "fold_summary_confidences.json").read_text())["arguments"]
        assert label == f"{row.model}_seed-{row.seed}"
        assert actual["--seeds" if row.model == "mol-1" else "--seed"] == str(row.seed)
        assert prediction["parameters"]["seed"] == row.seed
        assert f"Inference parameters for {label} ({prediction['checkpoint']}): {json.dumps(prediction['parameters'])}" in log
        assert log.count(f"Running {label} with ") == 1

    repeat = run_cli(tmp_path, "run", *args, "--seed", "1", "2")
    assert repeat.returncode == 0 and "Running " not in repeat.stdout
    assert msa_server.submitted == ["G"]
    assert all(row["inference"] == "reused" for row in read_table(root / "tasks.tsv"))

    extend = run_cli(tmp_path, "infer", *args, "--seed", "2", "3")
    assert extend.returncode == 0, extend.stdout + extend.stderr
    assert "Reused af2_seed-2" in extend.stdout and "Running mol-1_seed-3" in extend.stdout
    assert len(list((root / "infer").glob("*/fold.cif"))) == 6

    # A damaged historical record must not hide successful scores from the same run.
    bad = root / "infer/af2_seed-1/fold_summary_confidences.json"
    original = bad.read_bytes()
    bad.write_text("{")
    partial = run_cli(tmp_path, "score", "--result-dir", str(root))
    assert partial.returncode == 1
    report, = read_table(root / "summary.tsv")
    assert (report["planned"], report["completed"], report["failed"]) == ("4", "3", "1")
    assert (report["af2.n"], report["af2.seed"], report["mol-1.seed"]) == ("1", "2", "1")
    assert "af2_seed-1 (score)" in report["errors"]
    bad.write_bytes(original)
    repaired = run_cli(tmp_path, "score", "--result-dir", str(root))
    assert repaired.returncode == 0
    assert read_table(root / "summary.tsv")[0]["completed"] == "4"

    manifest = root / "infer/af2_seed-2/prediction.json"
    changed = json.loads(manifest.read_text())
    changed["parameters"]["recycles"] += 1
    manifest.write_text(json.dumps(changed))
    conflict = run_cli(tmp_path, "infer", *args, "--seed", "2")
    assert conflict.returncode == 1 and "without a matching completed prediction" in conflict.stdout


@pytest.mark.parametrize(("command", "seed"), [("run", "-1"), ("infer", "4294967296")])
def test_invalid_seed_is_rejected_before_stages(tmp_path, command, seed):
    result = run_cli(tmp_path, command, "-i", "input.tsv", "--model", "af2",
                     "--result-dir", "unused", "--seed", seed)
    assert result.returncode == 2 and "seed must be between" in result.stderr
    assert not (tmp_path / "unused").exists()


def test_run_collects_outputs_and_step_logs_in_one_directory(tmp_path, msa_server):
    import pandas as pd

    make_inputs(tmp_path)
    make_runner(tmp_path / "cf-af2", FAKE_CUDA)
    run = run_cli(
        tmp_path, "run", "-i", "input.tsv", "--model", "af2",
        "--cuda-dir", ".", "-o", "case results",
    )
    assert run.returncode == 0, run.stdout + run.stderr
    root = tmp_path / "case results"
    assert sorted(str(path.relative_to(root)) for path in root.rglob("*.log")) == ["infer.log", "msa.log", "score.log"]
    for stage in ("msa", "infer", "score"):
        log = (root / f"{stage}.log").read_text()
        for section in ("Options in effect:", "Start time:", "End time:", "Status: OK", "Exit code: 0"):
            assert section in log
    msa_log = (root / "msa.log").read_text()
    assert "MSA backend: direct HTTP" in msa_log and "[DONE]" in msa_log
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
    task, = read_table(root / "tasks.tsv")
    assert task["status"] == "ok" and float(task["pae_cutoff"]) == 10.5

    msa = run_cli(tmp_path, "msa", "-i", "query.fa", "--result-dir", "manual")
    assert msa.returncode == 0, msa.stdout + msa.stderr
    infer = run_cli(
        tmp_path, "infer", "-i", "input.tsv", "--model", "af2",
        "--cuda-dir", ".", "--result-dir", "manual",
    )
    assert infer.returncode == 0, infer.stdout + infer.stderr
    assert (tmp_path / "manual/infer/af2/fold.cif").is_file()


def test_run_stops_on_failed_msa_and_records_skipped_steps(tmp_path, msa_server):
    make_inputs(tmp_path)
    msa_server.fail = True
    run = run_cli(
        tmp_path, "run", "-i", "input.tsv", "--model", "af2",
        "--result-dir", "failed",
    )
    assert run.returncode == 1, run.stdout + run.stderr
    root = tmp_path / "failed"
    assert not list((root / "msa").rglob("0.a3m"))
    log = (root / "msa.log").read_text()
    assert "Status: FAILED" in log and "HTTP 503" in log
    task, = read_table(root / "tasks.tsv")
    assert task["status"] == "failed" and task["stage"] == "msa" and task["reason"]
    assert not read_table(root / "summary.tsv")[0]["af2.structure"]
    for stage in ("infer", "score"):
        assert "Status: SKIPPED" in (root / f"{stage}.log").read_text()
        assert not (root / stage).exists()


def setup_disopred(tmp_path, monkeypatch):
    from scripts.crop_tools import DATA_FILES

    disopred = tmp_path / "tools"
    bins = disopred / "bin"
    bins.mkdir(parents=True)
    data = disopred / "data"
    data.mkdir()
    (disopred / "dso_lib").mkdir()
    (disopred / "dso_lib/fixture.dso").write_text("fixture")
    for name in DATA_FILES:
        (data / name).write_text("fixture")
    monkeypatch.setenv("PATH", str(bins) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("STRUCTPPI_CROP_CACHE", str(tmp_path / "crop-cache"))
    monkeypatch.setenv("DISOPRED_HOME", str(disopred))
    monkeypatch.delenv("DSO_LIB_PATH", raising=False)
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(tmp_path / "runtime"))
    make_runner(bins / "psiblast", """import sys
from pathlib import Path
args = sys.argv
assert Path(args[args.index("-in_msa")+1]).read_text().count(">") == 2
assert args[args.index("-subject")+1] == "master.fa"
Path("profile.chk").write_text('seq-data iupacaa "' + Path("master.fa").read_text().splitlines()[1] + '"')
""")
    read_master = 'from pathlib import Path\ns = Path("master.fa").read_text().splitlines()[1]\n'
    make_runner(bins / "chkparse", read_master + 'assert "ncbistdaa" in Path("profile.chk").read_text()\nprint(len(s), s, sep="\\n")')
    make_runner(bins / "disopred2", 'from pathlib import Path\nPath("chain.diso").touch()')
    for name in ("diso_neu_net", "diso_neighb"):
        make_runner(bins / name, 'print("fixture")')
    make_runner(bins / "combine", read_master + 'for i, aa in enumerate(s, 1): print(i, aa, "." if aa == "G" else "*", 0.5)')
    return disopred


def test_run_trims_both_chains_before_inference(tmp_path, monkeypatch):
    root = tmp_path / "results"
    setup_disopred(tmp_path, monkeypatch)
    make_runner(tmp_path / "cf-af2", FAKE_CUDA + '''
assert Path("A.a3m").read_text().splitlines()[-1] == "A"
assert Path("B.a3m").read_text().splitlines()[-1] == "C"
''')
    for role, chain, hit in (("query", "AAAAAAAGAAAAAAA", "A"), ("target", "CCCCCCGCCCCCCCC", "C")):
        path = root / "msa" / role / "0.a3m"
        path.parent.mkdir(parents=True)
        (tmp_path / f"{role}.fa").write_text(f">{role}\n{chain}\n")
        path.write_text(f">{role}\n{chain}\n>hit\n{chain.replace('G', hit)}\n")
    (tmp_path / "input.tsv").write_text("AAAAAAAGAAAAAAA CCCCCCGCCCCCCCC\n")
    inputs = ("-i", "input.tsv", "--model", "af2", "--cuda-dir", ".", "--result-dir", "results")
    args = (*inputs, "--crop")
    run = run_cli(tmp_path, "run", *args)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "Status: OK" in (root / "trim.log").read_text()
    assert (root / "score/scores.csv").is_file()
    manifest = json.loads((root / "infer/af2/prediction.json").read_text())
    assert manifest["trim"]["original_residues"] == {"query": [8, 8], "target": [7, 7]}
    assert json.loads((root / "inputs.json").read_text()) == manifest["inputs"]
    resumed = run_cli(tmp_path, "infer", *args)
    assert resumed.returncode == 0 and "Reused af2" in resumed.stdout
    assert "Reused DISOPRED3" in (root / "trim.log").read_text()
    full = run_cli(tmp_path, "infer", *inputs)
    assert full.returncode and "different trimming" in full.stdout
    mapping = root / "trim/trim.json"
    original_mapping = mapping.read_text()
    edited = json.loads(original_mapping)
    edited["chains"]["target"]["start"] = 1
    mapping.write_text(json.dumps(edited))
    stale = run_cli(tmp_path, "infer", *args)
    assert stale.returncode and "Changed original residue range for target" in stale.stdout
    mapping.write_text(original_mapping)
    (root / "trim/query/trimmed.fa").write_text(">query\nA\n")
    refused = run_cli(tmp_path, "run", *args)
    assert refused.returncode and "Changed trim output" in refused.stdout
    for stage in ("infer", "score"):
        assert "Status: SKIPPED" in (root / f"{stage}.log").read_text()
