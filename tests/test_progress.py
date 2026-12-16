"""Progress belongs to the CLI. A completed inference counts once, even on retry or replay."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from scripts import cli_options, simplefold2_runner
from scripts.bench_batch import run_predictions
from scripts.pair_batch import Pair
from scripts.progress import InferenceProgress
from scripts.run_report import predictions
from test_infer_cuda import FAKE_CUDA, make_inputs, make_runner, run_cli
from test_pair_batch import setup_batch


def test_concurrent_events_reuse_failure_and_interrupt(monkeypatch, capsys):
    monkeypatch.setenv("STRUCTPPI_PROGRESS", "1")
    with pytest.raises(KeyboardInterrupt):
        with InferenceProgress(4) as progress:
            progress.event({"status": "running", "job": "af2"})
            assert progress.bar.n == 0
            rows = [{"status": "predicted"}, {"status": "predicted", "inference": "reused"},
                    {"status": "failed", "stage": "msa"}, {"status": "pending"}]
            with ThreadPoolExecutor(4) as workers:
                list(workers.map(progress.observe, [rows] * 8))
            assert progress.bar.n == 3
            raise KeyboardInterrupt
    last = capsys.readouterr().err.strip().splitlines()[-1]
    assert "3/4" in last and "reused=1" in last and "failed=1" in last
    assert progress.bar.disable


@pytest.mark.parametrize("command,output", [("infer", "-o"), ("infer", "--result-dir"), ("run", "-o")])
def test_single_pair_progress_stays_out_of_reports(tmp_path, monkeypatch, command, output):
    make_inputs(tmp_path)
    make_runner(tmp_path / "cf-af2", FAKE_CUDA)
    monkeypatch.setenv("STRUCTPPI_PROGRESS", "1")
    args = [command, "-q", "query.fa", "-t", "target.fa", "--no-msa", "--model", "af2", "--cuda-dir", ".",
            "--seed", "3", "4", "3", output, "results"]
    result = run_cli(tmp_path, *args)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Inference:" in result.stderr and "2/2" in result.stderr
    assert "Inference:" not in result.stdout and "STRUCTPPI_TASK" not in result.stdout
    if command == "run" or output == "--result-dir":
        reused = run_cli(tmp_path, *args)
        assert reused.returncode == 0 and "reused=2" in reused.stderr
        for path in (tmp_path / "results").rglob("*.log"):
            assert "Inference:" not in path.read_text()
            assert "STRUCTPPI_TASK" not in path.read_text()


def test_batch_dedup_and_failure_counts(tmp_path, monkeypatch):
    opts = setup_batch(tmp_path)
    monkeypatch.setenv("STRUCTPPI_PROGRESS", "1")
    args = ["run", *opts, "--no-msa", "--model", "boltz-2", "af2", "--seed", "1", "2"]
    preview = run_cli(tmp_path, *args, "--dry-run")
    assert preview.returncode == 0 and "Inference:" not in preview.stderr
    # Two unique pairs, two seeds each. The missing AF2 executable fails four jobs.
    run = run_cli(tmp_path, *args)
    assert run.returncode == 1 and "8/8" in run.stderr and "failed=4" in run.stderr
    rerun = run_cli(tmp_path, *args)
    assert rerun.returncode == 1 and "reused=4" in rerun.stderr and "failed=4" in rerun.stderr


def test_simplefold2_reports_all_seeds_per_query_before_batch_exit(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("STRUCTPPI_PROGRESS", "1")
    parser = argparse.ArgumentParser()
    cli_options.add_execution(parser)
    args = parser.parse_args(["--sampler", "reference", "--simplefold2-python", sys.executable,
                              "--seed-batch-size", "2", "--batch-size", "2"])
    args.no_msa = True
    refs = {Path(name): Pair(("G", seq), Path(name), {}) for name, seq in [("pair_1", "A"), ("pair_2", "C")]}
    jobs = list(predictions(["simplefold2"], [1, 2]))
    rows = {path: [dict(status="pending") for _ in jobs] for path in refs}
    published = Event()
    with InferenceProgress(4) as progress:
        finish = progress.finish

        def notify(key, **kwargs):
            finish(key, **kwargs)
            if progress.bar.n == 2:
                published.set()

        def worker(command, *args, **kwargs):
            metadata = Path(command[command.index("--out") + 1]) / "run_metadata.json"
            content = json.dumps({"queries": {"pair_2": {}, "unrelated": {}}})
            metadata.write_text(content)
            assert published.wait(5)
            assert progress.bar.n == 2 and metadata.read_text() == content
            # Simulate an incomplete prediction. Final validation must correct
            # both failure counts without counting either seed twice.
            return subprocess.CompletedProcess(command, 1)

        monkeypatch.setattr(progress, "finish", notify)
        monkeypatch.setattr(simplefold2_runner, "gpu_run", worker)
        run_predictions(tmp_path, refs, rows, jobs, {}, args, progress=progress)
        assert progress.bar.n == 4
    assert "failed=4" in capsys.readouterr().err.strip().splitlines()[-1]


def test_auto_suppresses_bars_in_redirected_output_and_preserves_tsv(tmp_path, monkeypatch):
    make_runner(tmp_path / "cf-af2", FAKE_CUDA)
    (tmp_path / "pairs.tsv").write_text("G G 1\nG G 0\n")
    args = ["bench", "pairs", "--no-msa", "-i", "pairs.tsv", "--model", "af2", "--cuda-dir", ".", "-o", "scores.tsv"]
    monkeypatch.delenv("STRUCTPPI_PROGRESS", raising=False)
    first = run_cli(tmp_path, *args)
    assert first.returncode == 0 and "Inference:" not in first.stderr
    expected = (tmp_path / "scores.tsv").read_bytes()
    monkeypatch.setenv("STRUCTPPI_PROGRESS", "1")
    second = run_cli(tmp_path, *args)
    assert second.returncode == 0 and "1/1" in second.stderr and "reused=1" in second.stderr
    assert "Inference:" not in (tmp_path / "scores.work/bench.log").read_text()
    assert expected == (tmp_path / "scores.tsv").read_bytes()
