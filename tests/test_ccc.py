"""Confident contacts count (Lambourne et al., 2026)."""

import json
import math

import numpy as np
import pytest

from scripts.calc_ipsae import read_ipsae, run_ipsae
from scripts.ipsae import confident_contact_counts, read_structure


@pytest.mark.parametrize("first,second,distance,expected", [
    ("LEU CD1", "VAL CG2", 5.0, 1),
    ("LEU CD1", "VAL CG2", 5.001, 0),
    ("LYS NZ", "ASP OD1", 5.5, 1),
    ("SER OG", "GLY N", 3.5, 1),
    ("GLY O", "GLY N", 5.501, 0),
    ("CYS SG", "CYS SG", 2.56, 1),
    ("CYS SG", "CYS SG", 2.561, 0),
    ("CYS SG", "MET SD", 2.0, 0),
    ("ALA CB", "ASP OD1", 2.0, 0),
])
def test_ccc_atom_contacts(tmp_path, first, second, distance, expected):
    # The two C-alpha atoms are far apart. Only the specified atoms can make contact.
    path = tmp_path / "model.pdb"
    lines = []
    for chain, site, ca, x in (("A", first, -10, 0), ("B", second, 15, distance)):
        residue, atom = site.split()
        for name, position in ((atom, x), ("CA", ca)):
            lines.append(f"ATOM  {len(lines)+1:5} {name:^4} {residue} {chain}  42    "
                         f"{position:8.3f}{0:8.3f}{0:8.3f}\n")
    path.write_text("".join(lines))
    counts = confident_contact_counts(read_structure(path), np.zeros((2, 2)))
    assert counts == {("A", "B"): expected, ("B", "A"): expected}


def test_ccc_direction_cutoff_and_distinct_residue_pairs(tmp_path):
    structure = tmp_path / "model.cif"
    structure.write_text("""data_model
loop_
_atom_site.id
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
1 CA ALA A 10 0 0 0
2 CB ALA A 10 1 0 0
3 N  ALA A 10 0 1 0
4 CA ALA B 20 4 0 0
5 CB ALA B 20 3 0 0
6 O  ALA B 20 3 1 0
7 CA GLY B 21 0 4 0
8 CA GLY B 22 0 0 6
9 C1' DA C 1 0 0 1
#
""")
    # Two contacting pairs, one exactly at the PAE cutoff. B22 is close for
    # cLIS but too far for any CCC contact. Chain C is a nucleic acid.
    pae = np.zeros((5, 5))
    pae[0, 1:4] = [3.999, 4.0, 1.0]
    data = tmp_path / "scores.json"
    data.write_text(json.dumps({"pae": pae.tolist()}))
    report = run_ipsae(data, structure, 2, 2)
    assert read_ipsae(report)["ccc"] == 1
    header, *lines = [line.split() for line in report.read_text().splitlines() if line.strip()]
    counts = {(row[0], row[1], row[header.index("Type")]): float(row[header.index("CCC")]) for row in lines}
    assert counts["A", "B", "asym"] == counts["A", "B", "max"] == 1
    assert counts["B", "A", "asym"] == 2
    assert math.isnan(counts["A", "C", "max"])
    assert math.isnan(counts["B", "C", "max"])
