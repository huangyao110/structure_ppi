import csv
import sys
import subprocess
import json
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from scripts import simplefold2_backend, screen
from test_pair_batch import fake_cif


@pytest.mark.parametrize("missing_confidence", [False, True])
def test_screen_handoff_requires_complete_ranking(tmp_path, monkeypatch, missing_confidence):
    query = tmp_path / "query.fa"
    query.write_text(">query\nACDE\n")
    target = tmp_path / "target.fa"
    target.write_text(">target1\nFGHIK\n>target2\nLMNPQ\n")
    msa = tmp_path / "msa"
    msa.mkdir()
    alignment = msa / "0.a3m"
    alignment.write_text(">query\nACDE\n")
    for seq in ("FGHIK", "LMNPQ"):
        folder = msa / seq
        folder.mkdir()
        (folder / "0.a3m").write_text(f">target\n{seq}\n")
    root = tmp_path / "result"
    downstream = []

    def fake_run(command, **kwargs):
        assert "cuda-graph" in command
        inputs = Path(command[command.index("--input") + 1])
        queries = json.loads(inputs.read_text())["queries"]
        output = Path(command[command.index("--out") + 1])
        assert len(queries) == 2
        for index, (name, pair) in enumerate(queries.items()):
            assert command[command.index("--msa-mode") + 1] == "provided"
            for chain in pair["chains"]:
                a3m = Path(chain["main_msa_file_paths"])
                assert root / "msa" in a3m.parents
                assert a3m.read_text().splitlines()[1] == chain["sequence"]
            folder = output / name / "seed_42"
            folder.mkdir(parents=True)
            (folder / f"{name}_seed_42_sample_0.cif").write_text(fake_cif(pair["chains"]))
            if index == 0 or not missing_confidence:
                (folder / f"{name}_seed_42_confidences.json").write_text(json.dumps({"iptm": 0.3 + index * 0.5}))
        return CompletedProcess(command, 0)

    def capture(root, pairs, jobs, args, *, selected, prepared_alignments):
        assert set(prepared_alignments) == {"ACDE", "FGHIK", "LMNPQ"}
        assert selected and [job.model for job in jobs] == ["af2", "boltz-2"]
        downstream.extend(pairs.values())
        return 0

    monkeypatch.setattr(screen.sf.environment, "simplefold2_python", lambda *args, **kw: sys.executable)
    monkeypatch.setattr(screen.sf.sf2_native, "compiler", lambda: None)
    monkeypatch.setattr(screen, "run_pairs", capture)
    monkeypatch.setattr(subprocess, "run", fake_run)
    argv = ["-q", str(query), "-t", str(target), "--output", str(root),
            "--top-k", "1", "--refine-model", "af2", "boltz-2", "--msa-dir", str(msa)]
    if missing_confidence:
        with pytest.raises(SystemExit) as exc:
            screen.main(argv)
        assert exc.value.code == 1
        assert not downstream
    else:
        assert screen.main(argv) == 0
        assert downstream == [(("query", "ACDE"), ("target2", "LMNPQ"))]
    with (root / "screen.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert [row["status"] for row in rows] == ["scored", "failed" if missing_confidence else "scored"]
    assert rows[0]["selected"] == ("0" if missing_confidence else "1")


def test_cuda_graph_preserves_coordinates_and_rng():
    sampler = pytest.importorskip("simplefold2.model.sampler")
    torch = sampler.torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    class Denoiser:
        use_self_conditioning = True

        def forward(self, noised_pos, t, feats, latent, self_cond_pos):
            if latent is None:
                latent = noised_pos.mean(dim=1, keepdim=True)
            velocity = noised_pos * t[:, None, None] + latent
            if self_cond_pos is not None:
                velocity = velocity + self_cond_pos * 0.125
            return {"predict_velocity": velocity, "latent": latent}

    graph_type = simplefold2_backend.graph_sampler(sampler.SimpleFoldSampler, torch, sampler.center_coords)
    noise = torch.arange(24, device="cuda", dtype=torch.float32).reshape(1, 8, 3) / 24
    batch = {"atom_pad_mask": torch.ones((1, 8), device="cuda")}
    results = []
    for sampler_type in (sampler.SimpleFoldSampler, graph_type):
        runner = sampler_type(progress=False, num_timesteps=24, use_self_cond=True, self_cond_t_min=0.20)
        runner.setup(Denoiser())
        rng = torch.Generator(device="cuda").manual_seed(42)
        result = runner.sample(noise, batch, generator=rng)
        results.append((result["denoised_coords"], rng.get_state()))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    assert torch.equal(results[0][1], results[1][1])
