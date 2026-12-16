"""Runtime provisioning, version selection and numerical checks for the CUDA bridge."""

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from scripts import cli_options as cli, config, managed_tools, sf2_native, simplefold2_runner
from test_bench_pairs import apple_backend
from test_infer_cuda import read_table, run_cli


def test_runtime_preparation_is_atomic_and_isolated(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(managed_tools, "uv_binary", lambda: "uv")
    monkeypatch.setenv("PYTHONPATH", "/other/site-packages")
    monkeypatch.setenv("VIRTUAL_ENV", "/wrong")
    folder = managed_tools.runtime_dir(tmp_path, "simplefold2")
    python = folder / "bin/python"

    def run(cmd, *, env, check):
        assert "VIRTUAL_ENV" not in env and "PYTHONPATH" not in env and check
        calls.append(cmd)
        if cmd[1] == "venv":
            python.parent.mkdir(parents=True, exist_ok=True)
            python.touch(mode=0o755)
        if len(calls) == 3:
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(RuntimeError, match="Could not prepare"):
        managed_tools.ensure(tmp_path, "simplefold2")
    assert not managed_tools.installed(tmp_path, "simplefold2")
    with ThreadPoolExecutor(3) as pool:
        assert list(pool.map(lambda _: managed_tools.ensure(tmp_path, "simplefold2"), range(3))) == [python] * 3
    assert [cmd[1] for cmd in calls] == ["venv", "pip", "-IB", "pip", "-IB"]
    assert config.SF2_REVISION in calls[1][-1]
    monkeypatch.setitem(managed_tools.PACKAGES, "simplefold2", ("updated", "import simplefold2"))
    assert not managed_tools.installed(tmp_path, "simplefold2")
    assert (folder / ".ready").is_file()


def test_versions_and_compatibility():
    parser = argparse.ArgumentParser()
    cli.add_sf2_version(parser)
    assert parser.parse_args([]).sf_model == config.MODELS["simplefold2"].checkpoint == "simplefold2_3b"
    for short, name in config.SF2_VARIANTS.items():
        assert parser.parse_args(["--sf-version", short.upper()]).sf_model == name
        assert parser.parse_args(["--sf-version", name]).sf_model == name
    assert parser.parse_args(["--sf-model", "My/Local"]).sf_model == "My/Local"
    with pytest.raises(SystemExit):
        parser.parse_args(["--sf-version", "missing"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--sf-model", "legacy", "--sf-version", "3b"])


def test_auto_selects_cuda_and_keeps_explicit_failures(tmp_path, monkeypatch, capsys):
    parser = argparse.ArgumentParser()
    cli.add_execution(parser)
    parser.set_defaults(device="cuda", devices=None, simplefold2_python=None)
    monkeypatch.setattr(managed_tools, "ensure", lambda root, tool: tmp_path / "python")
    monkeypatch.setattr(sf2_native, "compiler", lambda: None)
    opts = parser.parse_args([])
    simplefold2_runner.predictor_python(opts)
    assert opts.sampler == "cuda-graph" and opts.offload_plm
    assert "CUDA compiler unavailable" in capsys.readouterr().err
    with pytest.raises(RuntimeError, match="CUDA compiler unavailable"):
        simplefold2_runner.predictor_python(parser.parse_args(["--sampler", "native"]))
    monkeypatch.setattr(sf2_native, "build", lambda *args: tmp_path / "libsf2.so")
    opts = parser.parse_args([])
    simplefold2_runner.predictor_python(opts)
    assert opts.sampler == "native" and opts.offload_plm and opts.sf_library.name == "libsf2.so"


def test_query_timings_survive_temporary_worker_output(tmp_path, monkeypatch, capsys):
    parser = argparse.ArgumentParser()
    cli.add_execution(parser)
    parser.set_defaults(device="cuda")
    opts = parser.parse_args(["--sampler", "cuda-graph"])
    timings = {"sample_s": {"42": 1.25}, "total_s": 2.75}

    def run(command, *args, **kwargs):
        report = {"queries": {"q": {"timings": timings}}}
        (tmp_path / "run_metadata.json").write_text(json.dumps(report))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(simplefold2_runner, "gpu_run", run)
    simplefold2_runner.predict(
        tmp_path,
        {"q": (("G", "G"), [])},
        "python",
        opts,
        [opts.sf_model, None],
        None,
        None,
        seeds=[42],
        msa_mode="single",
        write_pae=True,
        log=None,
    )
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {
        "query": "q",
        "checkpoint": "simplefold2_3b",
        "sampler": "cuda-graph",
        "timings": timings,
    }


def test_bench_version_and_weight_directory(tmp_path):
    apple_backend(tmp_path)
    (tmp_path / "cases.csv").write_text("G,G,1\n")
    args = [
        "bench",
        "pairs",
        "--no-msa",
        "-i",
        "cases.csv",
        "-o",
        "scores.tsv",
        "--model",
        "sf2",
        "--simplefold2-python",
        str(tmp_path / "apple"),
        "--sampler",
        "reference",
        "--weights-dir",
        "weights",
        "--sf-version",
    ]
    run = run_cli(tmp_path, *args, "410m")
    assert run.returncode == 0, run.stderr
    root = tmp_path / "scores.work"
    meta = json.loads(next(root.rglob("prediction.json")).read_text())
    assert meta["checkpoint"] == "simplefold2_410m"
    assert Path(meta["backend"]["cache"]) == tmp_path / "weights"
    assert read_table(root / "bench_tasks.tsv")[0]["checkpoint"] == meta["checkpoint"]
    changed = run_cli(tmp_path, *args, "850m")
    assert changed.returncode != 0
    assert json.loads(next(root.rglob("prediction.json")).read_text())["checkpoint"] == meta["checkpoint"]


@pytest.fixture(scope="module")
def cuda(tmp_path_factory):
    torch = pytest.importorskip("torch")
    pytest.importorskip("simplefold2.model.build")
    nvcc = sf2_native.compiler()
    if not torch.cuda.is_available() or not nvcc:
        pytest.skip("requires a CUDA GPU and nvcc")
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield torch, sf2_native.build(tmp_path_factory.mktemp("native"), nvcc)
    finally:
        torch.set_float32_matmul_precision(previous)


def small_architecture(cfg):
    """Keep Apple's operators, head widths and window geometry, with fewer blocks."""
    arch = cfg["architecture"]
    arch.update(
        hidden_size=128, atom_hidden_size_dec=128, atom_hidden_size_enc=128, num_heads=2, atom_num_heads=2
    )
    arch["time_embedder"]["embed_dim"] = 128
    arch["velocity_module"].update(hidden_size=128, c_dim=128)
    for name in ("atom_encoder", "atom_decoder", "encoding_trunk", "flow_trunk"):
        trunk = arch[name]
        trunk.update(depth=1, hidden_size=128)
        if name.startswith("atom_"):
            trunk["local_attn_impl"] = "sdpa"
        trunk["block"]["hidden_size"] = 128
        trunk["block"]["self_attention_layer"].update(hidden_size=128, num_heads=2)


def one_block_architecture(cfg):
    """Keep the 3B projection shapes and atom windows, with just one block per stack."""
    for name in ("atom_encoder", "atom_decoder", "encoding_trunk", "flow_trunk"):
        trunk = cfg["architecture"][name]
        trunk["depth"] = 1
        if name.startswith("atom_"):
            trunk["local_attn_impl"] = "sdpa"


@pytest.mark.parametrize("tokens", [31, 257])
def test_structure_and_sampler(cuda, tokens):
    from simplefold2.model.build import build_architecture, load_config
    from simplefold2.model.sampler import build_sampler
    from tools.benchmark_sf2_cuda import example

    torch, lib = cuda
    torch.manual_seed(18)
    cfg = load_config("sf2_155m" if tokens == 31 else "sf2_3b")
    if tokens == 31:
        small_architecture(cfg)
    else:
        # Exercise both eight-lane attention grids with a partial final warp.
        one_block_architecture(cfg)
    arch = build_architecture(cfg).cuda().eval().requires_grad_(False)
    # Exercise non-zero modulation and velocity even with zero-initialized projections.
    for p in arch.parameters():
        if not torch.count_nonzero(p):
            p.normal_(0, 0.01)
    features, noise = example(torch, arch, tokens, "cuda")
    time = torch.tensor([0.5], device="cuda")
    for cond in (None, noise * 2):
        exp = arch(noise, time, dict(features), self_cond_pos=cond)
        actual = sf2_native.forward(lib, arch, noise, time, dict(features), cond)
        for key in ("predict_velocity", "latent", "flow_latent"):
            torch.testing.assert_close(actual[key], exp[key], rtol=2e-4, atol=5e-5)
    sampler = build_sampler(**cfg["sampler"], num_timesteps=4, progress=False)
    sampler.setup(arch)
    rng = torch.Generator(device="cuda")
    expected = sampler.sample(noise, dict(features), generator=rng.manual_seed(42))
    rng_state = rng.get_state()
    native = sf2_native.sample(lib, arch, sampler, noise, dict(features), rng.manual_seed(42))
    assert torch.equal(rng_state, rng.get_state())
    torch.testing.assert_close(native["denoised_coords"], expected["denoised_coords"], rtol=1e-4, atol=1e-4)
    with pytest.raises(ValueError, match="mapping"):
        bad = dict(features, atom_to_token_map=features["atom_to_token_map"] + 1)
        sf2_native.forward(lib, arch, noise, time, bad)


@pytest.mark.parametrize("tokens", [64, 257, 769])
def test_native_optimized_matches_baseline_bitwise(cuda, tokens):
    """Exercise partial four/eight-lane groups, local windows and TF32 graph replay."""
    from simplefold2.model.build import build_architecture, load_config
    from simplefold2.model.sampler import build_sampler
    from tools.benchmark_sf2_cuda import example

    torch, lib = cuda
    baseline = sf2_native.build(lib.parent.parent, sf2_native.compiler(), baseline=True)
    assert baseline != lib
    torch.manual_seed(198)
    cfg = load_config("sf2_3b")
    one_block_architecture(cfg)
    arch = build_architecture(cfg).cuda().eval().requires_grad_(False)
    for p in arch.parameters():
        if not torch.count_nonzero(p):
            p.normal_(0, 0.01)
    features, noise = example(torch, arch, tokens, "cuda")
    sampler = build_sampler(**cfg["sampler"], num_timesteps=16, progress=False)
    sampler.setup(arch)
    rng = torch.Generator(device="cuda")
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("medium")
        expected = sf2_native.sample(baseline, arch, sampler, noise, dict(features), rng.manual_seed(42))
        state = rng.get_state()
        actual = sf2_native.sample(lib, arch, sampler, noise, dict(features), rng.manual_seed(42))
        assert torch.equal(state, rng.get_state())
        coords = actual["denoised_coords"]
        assert coords.isfinite().all()
        assert torch.equal(coords.view(torch.int32), expected["denoised_coords"].view(torch.int32))
    finally:
        torch.set_float32_matmul_precision(previous)


def test_confidence_logits(cuda):
    from simplefold2.model.build import instantiate, load_config

    torch, lib = cuda
    torch.manual_seed(2)
    cfg = load_config("sf2_confidence")["confidence"]["head"]
    if weights := os.getenv("STRUCTPPI_TEST_SF2_HEAD"):
        from safetensors.torch import load_file

        with torch.device("meta"):
            head = instantiate(cfg)
        head.load_state_dict(load_file(weights), strict=True, assign=True)
    else:
        cfg["hidden_size"] = cfg["block"]["hidden_size"] = 128
        cfg["num_heads"] = 2
        cfg["block"]["self_attention_layer"].update(hidden_size=128, num_heads=2)
        head = instantiate(cfg)
        head.plddt_weight.data.normal_(0, 0.05)
    head.requires_grad_(False).eval().cuda()
    tokens, atoms = 37, 148
    a = torch.randn((1, tokens, cfg["hidden_size"]), device="cuda")
    b = torch.randn_like(a)
    xyz = torch.randn((1, atoms, 3), device="cuda") * 5
    token = torch.arange(tokens, device="cuda").view(1, tokens)
    atom = torch.arange(atoms, device="cuda")
    features = {k: token for k in ("residue_index", "entity_id", "asym_id", "sym_id")}
    features.update(
        token_to_rep_atom=torch.nn.functional.one_hot(token * 4, atoms).float(),
        atom_to_token_map=atom // 4,
        atom_to_tokatom_idx=atom % 4,
    )
    expected = head(a, b, xyz, features)
    actual = sf2_native.confidence(lib, head, a, b, xyz, features)
    for key in ("pae_logits", "pde_logits", "distogram_logits", "plddt_logits", "plddt"):
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-4, atol=5e-5)


def test_encoders(cuda):
    torch, lib = cuda
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("native BF16 requires Ampere or newer")
    pytest.importorskip("esm.models.esmc")
    pytest.importorskip("E1.config")
    from E1.config import E1Config
    from esm.models.esmc import ESMC
    from esm.tokenization import get_esmc_model_tokenizers
    from simplefold2.model.plm.e1 import E1MSAEmbedder, import_e1_modeling
    from simplefold2.model.plm.esmc import ESMCEmbedder

    def check(expected, actual):
        for x, y in zip(expected, actual, strict=True):
            assert x.shape == y.shape and x.dtype == y.dtype
            assert (x.float() - y.float()).norm() < 0.02 * x.float().norm()

    torch.manual_seed(42)
    model = ESMC(128, 2, 3, tokenizer=get_esmc_model_tokenizers(), use_flash_attn=False)
    model.eval().cuda().requires_grad_(False)
    rows = ["G" * 13, "A" * 8]
    expected = ESMCEmbedder(model)._forward_rows(rows)
    sf2_native.pack_plm(model.transformer)
    check(expected, sf2_native.esmc_rows(lib, model, rows))
    cfg = E1Config(
        hidden_size=128,
        intermediate_size=384,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=3,
        gated_mlp=True,
        clip_qkv=8,
        global_attention_every_n_layers=3,
    )
    model = import_e1_modeling().E1ForMaskedLM(cfg).eval().cuda().requires_grad_(False)
    seq = torch.tensor([[0] * 5 + [1] * 6, [0] * 7 + [-1] * 4])
    mask = [seq[0] == 1, seq[1] == 0]
    batch = dict(
        input_ids=torch.randint(1, 30, (2, 11)),
        sequence_ids=seq,
        within_seq_position_ids=torch.tensor([list(range(5)) + list(range(6)), list(range(7)) + [-1] * 4]),
        global_position_ids=torch.arange(11).expand(2, 11).contiguous(),
    )
    expected = E1MSAEmbedder(model)._query_states(batch, mask)
    sf2_native.pack_plm(model.model)
    check(expected, sf2_native.e1_states(lib, model.model, batch, mask))


def test_predictor_round_trip(cuda, tmp_path, monkeypatch):
    """Run the real featurizer, four networks and writers with small untrained weights."""
    torch, lib = cuda
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("native BF16 requires Ampere or newer")
    pytest.importorskip("esm.models.esmc")
    pytest.importorskip("E1.config")
    from E1.config import E1Config
    from esm.models.esmc import ESMC
    from esm.tokenization import get_esmc_model_tokenizers
    from simplefold2 import predict
    from simplefold2.confidence.scorer import ConfidenceScorer
    from simplefold2.data.query import Chain, Query
    from simplefold2.model import sf2
    from simplefold2.model.build import build_architecture, instantiate, load_config
    from simplefold2.model.plm import E1MSAEmbedder, ESMCEmbedder, FusedEmbedder, PLM_DIMS
    from simplefold2.model.plm.e1 import import_e1_modeling
    from scripts import sf2_batch
    from scripts.simplefold2_backend import configure_native
    from scripts.simplefold2_runner import normalize_output

    torch.manual_seed(44)
    for key in ("E1-600m_msa", "esmc_6b_fullseq"):
        monkeypatch.setitem(PLM_DIMS, key, dict(esm_s_dim=128, esm_num_layers=4))
    monkeypatch.setattr(sf2, "build_sampler", sf2.build_sampler)
    monkeypatch.setattr(predict, "Predictor", predict.Predictor)
    configure_native(lib)
    cfg = load_config("sf2_155m")
    small_architecture(cfg)
    cfg["sampler"].update(num_timesteps=4, progress=False)
    esmc = ESMC(128, 2, 3, tokenizer=get_esmc_model_tokenizers(), use_flash_attn=False)
    e1 = import_e1_modeling().E1ForMaskedLM(
        E1Config(
            hidden_size=128,
            intermediate_size=384,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_hidden_layers=3,
            gated_mlp=True,
            clip_qkv=8,
            global_attention_every_n_layers=3,
        )
    )
    embedder = FusedEmbedder([E1MSAEmbedder(e1), ESMCEmbedder(esmc)]).requires_grad_(False)
    model = sf2.SF2Model(cfg, build_architecture(cfg), embedder, device="cuda", offload_plm=True)
    head = load_config("sf2_confidence")["confidence"]["head"]
    head["hidden_size"] = head["block"]["hidden_size"] = 128
    head["num_heads"] = 2
    head["block"]["self_attention_layer"].update(hidden_size=128, num_heads=2)
    scorer = ConfidenceScorer(cfg, build_architecture(cfg), instantiate(head))
    predictor = predict.Predictor(model, confidence_model=scorer, write_pae=True, offload_plm=True)
    # Force a small device budget so every phase must restore the host mappings.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (0, 0))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    for name in ("first", "second"):
        chains = [
            Chain(molecule_type="protein", chain_ids=[key], sequence=seq)
            for key, seq in zip("AB", config.DOCTOR_SAMPLE_CHAINS.values(), strict=True)
        ]
        result = predictor.run_query(Query(name, chains), tmp_path / name, seeds=[42], msa_mode="single")
        target = tmp_path / (name + "-result")
        normalize_output(tmp_path, name, 42, target)
        assert result["timings"]["sample_s"] and (target / "fold.cif").is_file()
        assert esmc.embed.weight.device.type == "cpu"
        assert next(esmc.transformer.parameters()).dtype == torch.float32
    # A failed middle input must leave adjacent query IDs, seeds and outputs intact.
    placements = []
    original = predictor._place

    def place(phase, length):
        if not placements or phase != placements[-1]:
            placements.append(phase)
        original(phase, length)

    predictor._place = place
    out = tmp_path / "batch"
    queries = [
        Query(
            name,
            [
                Chain(molecule_type="protein", chain_ids=[key], sequence=seq)
                for key, seq in zip("AB", config.DOCTOR_SAMPLE_CHAINS.values(), strict=True)
            ],
        )
        for name in ("a", "invalid", "b")
    ]
    validate = predict.validate

    def validate_query(query):
        if query.name == "invalid":
            raise ValueError("invalid test query")
        return validate(query)

    monkeypatch.setattr(predict, "validate", validate_query)
    results = predictor.run(queries, out, seeds=[42, 43], msa_mode="single")
    assert "error" in results["invalid"]
    assert placements == ["plm", "trunk", "confidence"]
    for name in ("a", "b"):
        assert results[name]["seeds"] == [42, 43]
        assert len(results[name]["structures"]) == 2
        for seed in (42, 43):
            normalize_output(out, name, seed, tmp_path / f"result-{name}-{seed}")
        single = json.loads((tmp_path / "first/seed_42/first_seed_42_confidences.json").read_text())
        staged = json.loads((out / f"{name}/seed_42/{name}_seed_42_confidences.json").read_text())
        assert staged == single

    # The same frozen model can now retain two stages. Exercise the resident
    # PLM buffer, including its reuse after switching back from confidence.
    predictor._release(set())
    predictor.resident_worker = True
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (64 * 2**30, 64 * 2**30))
    monkeypatch.setattr(sf2_batch, "available_host_bytes", lambda: 80 * 2**30)

    def run_one(folder):
        root = tmp_path / folder
        result = predictor.run(queries[:1], root, seeds=[42], msa_mode="single")
        assert "error" not in result["a"], result
        assert json.loads((root / "a/seed_42/a_seed_42_confidences.json").read_text()) == single

    for folder in ("overlap", "repeated"):
        run_one(folder)
        assert predictor.transfer_stream is not None and predictor.packed_host
        assert not predictor.overlap_disabled

    # A failed background upload is retried serially with no extra seed.
    predictor._release(set())
    upload = predictor._upload
    attempts = []

    def fail_upload(phase):
        attempts.append(phase)
        if attempts == ["plm"]:
            raise torch.cuda.OutOfMemoryError("simulated transfer OOM")
        upload(phase)

    monkeypatch.setattr(predictor, "_upload", fail_upload)
    run_one("upload-fallback")
    assert attempts == ["plm", "plm", "trunk", "confidence"]
    assert predictor.overlap_disabled and len(predictor.host_weights) == 1

    # A foreground allocation can also fail while the other model transfers.
    predictor.overlap_disabled = False
    sample = model.sample
    calls = []

    def fail_sample(*args, **kwargs):
        calls.append(kwargs["generator"].initial_seed())
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError("simulated sampling OOM")
        return sample(*args, **kwargs)

    monkeypatch.setattr(model, "sample", fail_sample)
    run_one("sampling-fallback")
    assert calls == [42, 42] and predictor.overlap_disabled
