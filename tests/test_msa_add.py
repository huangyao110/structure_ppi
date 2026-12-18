"""Offline union of reusable MSA caches."""

import pytest

from scripts import config, msa_cache
from scripts.infer_cuda import find_alignments
from scripts.utils import build_hash_output_dir, md5_str, read_hash_dir_map
from test_infer_cuda import run_cli


def alignment(folder, content):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / config.A3M_FILENAME
    path.write_text(content)
    return path


@pytest.mark.parametrize("options", [
    ("--msa-dir", "first,", "second", "--msa-out"),
    ("msa-dir", "first,", "second,", "msa-out"),
])
def test_msa_add_rebuilds_a_standalone_index_and_preserves_first_alignment(tmp_path, monkeypatch, options):
    first, second = tmp_path / "first", tmp_path / "second"
    chosen = alignment(first / "legacy", "#2\t1\n>original\ng\nV\n>hit\nG-\n")
    alignment(first / "z", ">other\nGV\n")
    alignment(first / ".msa-work-interrupted/1", ">partial\nT\n")
    alignment(second / "legacy", ">another\nGV\n>other\n-V\n")
    other = alignment(second, ">second\nAA\n")
    alignment(second / "malformed", "no header\n")
    (second / "notes.txt").write_text("unrelated")
    (first / config.MSA_INDEX_FILENAME).write_text("stale index\n")
    original = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    # This command must work without activating the prediction environment.
    monkeypatch.setenv("STRUCTPPI_ENV_DIR", str(tmp_path))
    (tmp_path / config.RUNTIME_FILENAME).write_text("invalid json")
    result = run_cli(tmp_path, "msa", "add", *options, "new/merged")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "duplicates=2" in result.stdout and "invalid=1" in result.stdout
    assert all(path.read_bytes() == data for path, data in original.items())
    output = tmp_path / "new/merged"
    expected = {md5_str(seq): build_hash_output_dir(output, md5_str(seq), config.MSA_HASH_DEPTH)
                for seq in ("GV", "AA")}
    assert read_hash_dir_map(output) == expected
    files = find_alignments(output, ("GV", "AA"))
    assert {p for p in output.rglob("*") if p.is_file()} == {*files, output / config.MSA_INDEX_FILENAME}
    for src, dst in zip((chosen, other), files, strict=True):
        assert src.read_bytes() == dst.read_bytes() and not src.samefile(dst)


def test_msa_add_multiple_input_forms_and_offline_reuse(tmp_path):
    for folder, sequence in zip(("a", "b", "dir, with comma", "d"), "ACGT", strict=True):
        alignment(tmp_path / folder, f">id\n{sequence}\n")
    output = tmp_path / "merged"
    output.mkdir()
    result = run_cli(tmp_path, "msa", "add", "--msa-dir", "a,b", "--msa-dir", "dir, with comma", "d",
                     "-o", "merged", "--depth", "0")
    assert result.returncode == 0, result.stdout + result.stderr
    assert read_hash_dir_map(output) == {md5_str(seq): output / md5_str(seq) for seq in "ACGT"}
    (tmp_path / "input.fa").write_text("".join(f">{seq}\n{seq}\n" for seq in "ACGT"))
    result = run_cli(tmp_path, "msa", "-i", "input.fa", "--msa-dir", "merged", "--msa-offline", "-o", "local")
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(read_hash_dir_map(tmp_path / "local")) == 4


@pytest.mark.parametrize("source,output", [
    ("missing", "merged"), ("first", "first"), ("first", "first/merged"),
    ("first", "occupied"), ("first", "occupied/keep.txt"), ("empty", "merged"),
])
def test_msa_add_rejects_unsafe_paths_and_empty_inputs(tmp_path, source, output):
    original = alignment(tmp_path / "first", ">q\nG\n")
    (tmp_path / "empty").mkdir()
    (tmp_path / "occupied").mkdir()
    note = tmp_path / "occupied/keep.txt"
    note.write_text("keep")
    result = run_cli(tmp_path, "msa", "add", "-i", source, "--msa-out", output)
    assert result.returncode == 1 and "msa add:" in result.stderr
    assert not (tmp_path / "merged").exists() and not (tmp_path / "first/merged").exists()
    assert note.read_text() == "keep" and original.read_text() == ">q\nG\n"


def test_msa_add_does_not_publish_partial_copies(tmp_path, monkeypatch):
    source = tmp_path / "source"
    alignment(source / "a", ">a\nA\n")
    alignment(source / "b", ">b\nV\n")
    copy = msa_cache.shutil.copyfile

    def corrupt_second(src, dest):
        copy(src, dest)
        if src.parent.name == "b":
            dest.write_text(">changed\nT\n")

    monkeypatch.setattr(msa_cache.shutil, "copyfile", corrupt_second)
    with pytest.raises(ValueError, match="changed during import"):
        msa_cache.merge_msa_directories([source], tmp_path / "merged")
    assert list(tmp_path.iterdir()) == [source]
