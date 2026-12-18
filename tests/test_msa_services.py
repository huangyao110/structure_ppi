"""Exercise the LAN and ticket protocols concurrently without external network access."""

from threading import Barrier

import pytest

from scripts import bench, config, msa, msa_client, screen, workflow
from test_infer_cuda import serve_msa
from test_pair_batch import setup_batch


@pytest.fixture
def servers(tmp_path, monkeypatch):
    settings = tmp_path / "config/structppi"
    settings.mkdir(parents=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(settings.parent))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1")
    monkeypatch.setenv("no_proxy", "localhost,127.0.0.1")
    monkeypatch.setenv(config.MSA_SERVER_ENV, "http://127.0.0.1:1/ignored")
    with serve_msa() as local, serve_msa() as public:
        (settings / "msa.toml").write_text(f'url = "{local.url}"\n')
        # Hosts, not ports, identify the public quota. Both test servers are loopback.
        public.url = public.url.replace("127.0.0.1", "localhost")
        monkeypatch.setattr(config, "COLABFOLD_MSA_URL", public.url)
        yield local, public


def direct_sequences(local):
    return [body["sequence"] for _, _, body in local.direct_requests]


def test_shared_queue_limits_only_public_service_and_publishes_once(tmp_path, monkeypatch, servers):
    local, public = servers
    monkeypatch.setenv(config.MSA_USERNAME_ENV, "private")
    monkeypatch.setenv(config.MSA_PASSWORD_ENV, "secret")
    # A serialized pool or a static half-and-half split cannot pass this barrier.
    local.barrier = public.barrier = Barrier(4, timeout=8)
    cache = tmp_path / "out"
    hit = cache / "existing/0.a3m"
    hit.parent.mkdir(parents=True)
    hit.write_text(">cached\nC\n")
    records = [(str(i), seq) for i, seq in enumerate("CGVATV")]
    ready, log = [], []
    args = dict(n_cpu=4, timeout=12, msa_server=["local", "colabfold"], on_ready=ready.extend, emit=log.append)
    found = msa.ensure_alignments(records, cache, **args)
    assert public.submitted == ["V"]
    assert sorted(direct_sequences(local)) == ["A", "G", "T"]
    assert set(public.authorizations) == set(local.authorizations) == {None}
    assert len(ready) == len(set(ready)) == len(found) == 5 and ready[0] == hit
    assert all(msa.a3m_query(path) == sequence for sequence, path in found.items())
    assert any(f"{public.url}=1" in line and f"{local.url}=3" in line for line in log)
    assert msa.ensure_alignments(records, cache, **args) == found
    assert len(public.submitted) == 1 and len(local.direct_requests) == 3


@pytest.mark.parametrize("failure", ["http", "invalid", "timeout"])
def test_public_failure_drains_to_local_without_more_public_requests(tmp_path, servers, failure):
    local, public = servers
    public.fail = failure == "http"
    public.stall = failure == "timeout"
    if failure == "invalid":
        public.replacements["V"] = "A"
    ready = []
    records = [(s, s) for s in "GVACT"]
    found = msa.ensure_alignments(records, tmp_path / "out", n_cpu=2, timeout=2 if public.stall else 10,
                                  msa_server=["colabfold", "local"], on_ready=ready.extend)
    assert public.submitted == ["V"]
    assert sorted(direct_sequences(local)) == sorted("GVACT")
    assert len(ready) == len(set(ready)) == len(found) == 5
    assert not list((tmp_path / "out").glob(".msa-work-*"))


def test_local_failure_is_not_forwarded_to_public(tmp_path, servers):
    local, public = servers
    local.fail = True
    found = msa.ensure_alignments([("one", "G"), ("two", "V")], tmp_path / "out", n_cpu=2, timeout=5,
                                  msa_server=["local", "colabfold"], strict=False)
    assert direct_sequences(local) == ["G"] and public.submitted == ["V"]
    assert list(found) == ["V"]


def test_single_worker_or_occupied_public_slot_keeps_local_queue_moving(tmp_path, servers):
    local, public = servers
    records = [("one", "G"), ("two", "V")]
    options = dict(timeout=5, msa_server=["local", "colabfold"])
    msa.ensure_alignments(records, tmp_path / "serial", n_cpu=1, **options)
    with msa.colabfold_slot(wait=False):
        local.barrier = Barrier(2, timeout=3)
        msa.ensure_alignments(records, tmp_path / "busy", n_cpu=2, **options)
    assert not public.requests and sorted(direct_sequences(local)) == list("GGVV")


def test_explicit_local_requires_toml_and_offline_never_resolves_services(tmp_path, servers):
    local, public = servers
    (tmp_path / "config/structppi/msa.toml").unlink()
    records = [("one", "G"), ("two", "V")]
    options = dict(n_cpu=2, timeout=5, msa_server=["local", "colabfold"])
    with pytest.raises(ValueError, match="msa.toml"):
        msa.ensure_alignments(records, tmp_path / "out", **options)
    assert msa.ensure_alignments(records, tmp_path / "out", offline=True, strict=False, **options) == {}
    assert not local.requests and not public.requests


def test_cli_managed_results_and_explicit_service_choices(tmp_path, servers):
    local, public = servers
    query = tmp_path / "input.fa"
    query.write_text(">query\nG\n>target\nV\n")
    args = ["-i", str(query), "--result-dir", str(tmp_path / "out"), "--msa-server", "local", "colabfold"]
    assert msa.main(args) == 0
    assert public.submitted == ["V"] and direct_sequences(local) == ["G"]
    log = (tmp_path / "out/msa.log").read_text()
    assert f"from {local.url}" in log and f"from {public.url}" in log
    assert msa_client.server_plan(["local"]).primary == local.url
    assert msa_client.server_plan(["colabfold"]) == msa_client.ServerPlan(public.url)
    assert msa_client.server_plan([local.url, "colabfold"]) == msa_client.server_plan(["local", "colabfold"])
    with pytest.raises(ValueError, match="--msa-server"):
        msa_client.server_plan(["local", "https://unrelated.invalid"])


@pytest.mark.parametrize("entry", [workflow, bench, screen], ids=["run", "bench", "screen"])
def test_workflows_share_the_same_dispatch_and_cache(tmp_path, monkeypatch, servers, entry):
    local, public = servers
    monkeypatch.chdir(tmp_path)
    args = setup_batch(tmp_path)
    if entry is bench:
        (tmp_path / "pairs.tsv").write_text("G A 1\nG C 0\n")
        args = ["pairs", "-i", "pairs.tsv", "--cuda-dir", ".", "-o", "out"]
    args.extend(["--model", "boltz-2", "--msa-server", "local", "colabfold", "--msa-cpu", "3"])
    local.barrier = public.barrier = Barrier(3, timeout=8)
    assert entry.main(args) == 0
    assert entry.main([*args, "--msa-offline"]) == 0
    assert len(public.submitted) == 1
    assert sorted(direct_sequences(local) + public.submitted) == ["A", "C", "G"]
