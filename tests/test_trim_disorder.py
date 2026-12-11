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
