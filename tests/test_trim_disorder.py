import pytest

from scripts.trim_disorder import crop_alignment, prepare_checkpoint, retained_range, write_profile_alignment


def test_profile_and_crop_use_query_columns(tmp_path):
    source = tmp_path / "0.a3m"
    source.write_text("#5\t1\n>first\nACDEF\n>hit\nxA.yBz-\nEtFs\n>ends\nA---F\n")
    aligned, cropped = tmp_path / "aligned.fa", tmp_path / "crop.a3m"
    assert write_profile_alignment(source, "ACDEF", aligned) == 3
    assert aligned.read_text().splitlines()[3] == "AB-EF"
    crop_alignment(source, cropped, "ACDEF", 2, 4)
    assert cropped.read_text() == ">first\nCDE\n>hit\nBz-E\n"
    crop_alignment(source, cropped, "ACDEF", 1, 5)
    assert "xA.yBz-EtFs" in cropped.read_text()

    source.write_text(">first\nACDEF\n>hit\nA---\n")
    with pytest.raises(ValueError, match="columns"):
        write_profile_alignment(source, "ACDEF", aligned)
    source.write_text(">first\nACDEF\n>duplicate\nACDEF\n")
    with pytest.raises(ValueError, match="homologous row"):
        write_profile_alignment(source, "ACDEF", aligned)


def test_disopred_labels_override_rounded_scores_and_preserve_linkers(tmp_path):
    diso = tmp_path / "chain.diso"
    diso.write_text("# DISOPRED\n1 A * 0.60\n2 C . 0.50\n3 D * 0.90\n4 E . 0.30\n5 F * 0.51\n")
    assert retained_range(diso, "ACDEF") == (2, 4)
    with pytest.raises(ValueError, match="residue 3"):
        retained_range(diso, "ACGEF")
    diso.write_text("1 A * 0.91\n")
    with pytest.raises(ValueError, match="entire chain"):
        retained_range(diso, "A")
    with pytest.raises(ValueError, match="Incomplete"):
        retained_range(diso, "AC")


def test_checkpoint_conversion_changes_only_query_encoding(tmp_path):
    path = tmp_path / "matrix.chk"
    path.write_text('seq-data iupacaa "AC\nX"\nfreqRatios { 1 }\nscores { 2 }')
    prepare_checkpoint(path, "ACX")
    assert path.read_text() == "seq-data ncbistdaa '010315'H\nfreqRatios { 1 }\nscores { 2 }"
    prepare_checkpoint(path, "ACX")


@pytest.fixture
def synthetic_crops(tmp_path, monkeypatch):
    from scripts import trim_disorder
    from test_infer_cuda import setup_disopred

    setup_disopred(tmp_path, monkeypatch)
    paths = {}
    for letter in "ACDE":
        chain = letter * 7 + "G" + letter * 7
        path = tmp_path / f"{letter}.a3m"
        path.write_text(f">query\n{chain}\n>hit\n{letter * len(chain)}\n")
        paths[chain] = path

    calls = []

    def predict(chain, source, directory, tools):
        calls.append(chain)
        (directory / "disorder.diso").write_text("".join(
            f"{i} {aa} {'.' if aa == 'G' else '*'} 0.5\n" for i, aa in enumerate(chain, 1)))
        return 2

    monkeypatch.setattr(trim_disorder, "predict", predict)
    return paths, calls


def test_chain_reuse_distinguishes_msa_content_and_preserves_roles(tmp_path, synthetic_crops):
    from scripts.trim_disorder import trim_pair, trim_session

    paths, calls = synthetic_crops
    a, b, *_ = paths
    first, reverse = tmp_path / "first", tmp_path / "reverse"
    with trim_session(tmp_path, 2) as session:
        trim_pair((a, b), [paths[a], paths[b]], first, session=session)
        duplicate = tmp_path / "same.a3m"
        duplicate.write_bytes(paths[a].read_bytes())
        trim_pair((b, a), [paths[b], duplicate], reverse, session=session)
        assert sorted(calls) == [a, b]
        assert (reverse / "target/trimmed.fa").read_text() == ">target\nG\n"
        assert (first / "query/trimmed.fa").read_text() == ">query\nG\n"
        assert not (first / "query/0.a3m").samefile(reverse / "target/0.a3m")
        duplicate.write_text(duplicate.read_text().replace(">hit", ">different"))
        trim_pair((a, a), [duplicate, duplicate], tmp_path / "same", session=session)
        assert calls.count(a) == 2
        assert ">different" in (tmp_path / "same/query/0.a3m").read_text()
        with pytest.raises(ValueError, match="Trim inputs or installation changed"):
            trim_pair((b, a), [paths[b], duplicate], reverse, session=session)
    assert not list(tmp_path.glob(".trim-*"))


def test_rejected_pair_cannot_seed_a_new_case(tmp_path, synthetic_crops, monkeypatch):
    # Isolate pair verification from the independent, valid cross-run cache.
    monkeypatch.setenv("STRUCTPPI_CROP_CACHE", "off")
    from scripts.trim_disorder import trim_pair, trim_session

    paths, calls = synthetic_crops
    a, b, *_ = paths
    first = tmp_path / "first"
    trim_pair((a, b), [paths[a], paths[b]], first)
    (first / "target/trimmed.fa").write_text(">edited\nG\n")
    calls.clear()
    with trim_session(tmp_path, 2) as session:
        with pytest.raises(ValueError, match="Changed trim output"):
            trim_pair((a, b), [paths[a], paths[b]], first, session=session)
        trim_pair((a, a), [paths[a], paths[a]], tmp_path / "second", session=session)
    assert calls == [a]


def test_crop_streams_ready_cases_and_isolates_shared_failures(tmp_path, monkeypatch, synthetic_crops):
    from functools import partial
    from pathlib import Path
    from threading import Event
    from types import SimpleNamespace

    from scripts import case_pipeline, pair_batch, trim_disorder
    from scripts.workflow import pair_identity

    paths, calls = synthetic_crops
    a, b, c, d = paths
    inputs = [(a, b), (b, a), (a, c), (d, a), (b, d)]
    refs = {Path(str(i)): pair_batch.Pair(pair, Path("pairs") / str(i), pair_identity(pair))
            for i, pair in enumerate(inputs)}
    rows = {k: [dict(status="pending")] for k in refs}
    started, released = Event(), Event()
    original = trim_disorder.predict
    ready = []

    def slow(chain, *args):
        if chain == c:
            started.set()
            assert released.wait(5), "waiting for the entire crop stage blocks inference"
        if chain == d:
            calls.append(chain)
            raise ValueError("bad fixture")
        return original(chain, *args)

    def prepare(root, refs, args, accept):
        accept(list(paths.values()))
        return ""

    def predict(root, batch, tasks, *args, **kwargs):
        assert started.wait(5)
        if not released.is_set():
            assert Path("2") not in batch
            released.set()
        for name, ref in batch.items():
            assert ref.sequences == ("G", "G") and ref.trim
            ready.append(name)
            tasks[name][0].update(status="ok", stage="score")

    def fail(entries, stage, reason):
        entries[0].update(status="failed", stage=stage, reason=str(reason))

    monkeypatch.setattr(trim_disorder, "predict", slow)
    crop = partial(pair_batch.crop_pairs, tmp_path, refs, rows, fail, 4, export=True)
    args = SimpleNamespace(score_workers=1, msa_cpu=4)
    case_pipeline.run_cases(tmp_path, refs, rows, [object()], args, None, fail,
                            prepare=prepare, predict_cases=predict, transform=crop)
    assert sorted(ready) == [Path("0"), Path("1"), Path("2")]
    assert sorted(calls) == sorted(paths)
    for name in ("3", "4"):
        row, = rows[Path(name)]
        assert row["stage"] == "trim" and "bad fixture" in row["reason"]
        case = tmp_path / "pairs" / name
        assert "Status: FAILED" in (case / "trim.log").read_text()
        assert not (case / "trim").exists()
    assert not list(tmp_path.glob(".trim-*"))


def test_resume_seeds_both_roles_before_new_pairs(tmp_path, synthetic_crops):
    from pathlib import Path
    from threading import Event

    from scripts import pair_batch
    from scripts.trim_disorder import trim_pair
    from scripts.workflow import pair_identity

    paths, calls = synthetic_crops
    a, b, c, _ = paths
    trim_pair((a, b), [paths[a], paths[b]], tmp_path / "pairs/old/trim")
    calls.clear()
    refs = {Path(name): pair_batch.Pair(pair, Path("pairs") / name, pair_identity(pair))
            for name, pair in (("new", (b, a)), ("extra", (a, c)), ("old", (a, b)))}
    ready = []
    with pair_batch.crop_pairs(tmp_path, refs, {}, None, 3, paths, ready.extend, Event(), export=True) as submit:
        submit(list(refs), list(paths)[:3])
    assert sorted(ready) == sorted(refs)
    assert calls == [c]
    assert "Reused DISOPRED3" in (tmp_path / "pairs/old/trim.log").read_text()


def test_single_chain_can_finish_before_partner_msa(tmp_path, monkeypatch, synthetic_crops):
    from functools import partial
    from pathlib import Path
    from threading import Event
    from types import SimpleNamespace

    from scripts import case_pipeline, pair_batch, trim_disorder
    from scripts.workflow import pair_identity

    paths, calls = synthetic_crops
    a, b, *_ = paths
    key = Path("pair")
    ref = pair_batch.Pair((a, b), Path("pairs") / key, pair_identity((a, b)))
    refs = {key: ref}
    rows = {key: [dict(status="pending")]}
    done = Event()
    original = trim_disorder.crop_chain

    def observe(chain, *args):
        result = original(chain, *args)
        if chain == a:
            done.set()
        return result

    def prepare(root, refs, args, accept):
        accept([paths[a]])
        assert done.wait(5), "a chain should only wait for its own MSA"
        assert calls == [a] and ref.trim is None
        accept([paths[a], paths[b]])
        return ""

    def predict(root, batch, tasks, *args, **kwargs):
        assert batch[key].sequences == ("G", "G")
        assert [p.read_text().splitlines()[-1] for p in batch[key].a3ms] == ["A", "C"]
        tasks[key][0].update(status="ok", stage="score")

    monkeypatch.setattr(trim_disorder, "crop_chain", observe)
    crop = partial(pair_batch.crop_pairs, tmp_path, refs, rows, None, 1, export=True)
    case_pipeline.run_cases(tmp_path, refs, rows, [object()], SimpleNamespace(score_workers=1), None, None,
                            prepare=prepare, predict_cases=predict, transform=crop)
    assert calls == [a, b] and rows[key][0]["status"] == "ok"


def test_standalone_chain_survives_session_without_partner(tmp_path, synthetic_crops, monkeypatch):
    from scripts import config
    from scripts.trim_disorder import trim_session

    paths, calls = synthetic_crops
    chain = next(iter(paths))
    with trim_session(tmp_path, 1) as session:
        session.prefetch(chain, paths[chain]).result()
    assert not list(tmp_path.glob(".trim-chains-*"))
    with trim_session(tmp_path, 1) as session:
        assert session.prefetch(chain, paths[chain]).result().cached
    monkeypatch.setattr(config, "DISOPRED_PROFILE_ROWS", 512)
    with trim_session(tmp_path, 1) as session:
        assert not session.prefetch(chain, paths[chain]).result().cached
    assert calls == [chain, chain]


def test_concurrent_sessions_compute_one_copy(tmp_path, synthetic_crops):
    from scripts.trim_disorder import trim_session

    paths, calls = synthetic_crops
    chain = next(iter(paths))
    with trim_session(tmp_path, 1) as first, trim_session(tmp_path, 1) as second:
        jobs = [s.prefetch(chain, paths[chain]) for s in (first, second)]
        results = [job.result(timeout=5) for job in jobs]
        assert sum(r.cached for r in results) == 1
        assert results[0].digests == results[1].digests
        assert results[0].directory != results[1].directory
    assert calls == [chain]


def test_verified_legacy_pair_populates_cache_and_unwritable_cache_is_optional(tmp_path, synthetic_crops, monkeypatch):
    from scripts.trim_disorder import trim_pair

    paths, calls = synthetic_crops
    a, b, *_ = paths
    root = tmp_path / "old"
    blocked = tmp_path / "file"
    blocked.touch()
    with monkeypatch.context() as old:
        old.setenv("STRUCTPPI_CROP_CACHE", str(blocked))
        trim_pair((a, b), [paths[a], paths[b]], root)
    assert sorted(calls) == [a, b]
    calls.clear()
    trim_pair((a, b), [paths[a], paths[b]], root)
    trim_pair((b, a), [paths[b], paths[a]], tmp_path / "new")
    assert calls == []
