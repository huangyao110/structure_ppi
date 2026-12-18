# ipsae.py
# script for calculating the ipSAE score for scoring pairwise protein-protein interactions in AlphaFold2 and AlphaFold3 models
# https://www.biorxiv.org/content/10.1101/2025.02.10.637595v2

# Also calculates:
#    pDockQ: Bryant, Pozotti, and Eloffson. https://www.nature.com/articles/s41467-022-28865-w
#    pDockQ2: Zhu, Shenoy, Kundrotas, Elofsson. https://academic.oup.com/bioinformatics/article/39/7/btad424/7219714
#    LIS: Kim, Hu, Comjean, Rodiger, Mohr, Perrimon. https://www.biorxiv.org/content/10.1101/2024.02.19.580970v1
#    CCC: Lambourne et al. https://doi.org/10.1038/s41467-026-70942-x

# Roland Dunbrack
# Fox Chase Cancer Center
# version 4
# January 3, 2026: Fixed Boltz2 issues (PDB and mmCIF format; chainIDs)
# MIT license: script can be modified and redistributed for non-commercial and commercial use, as long as this information is reproduced.

# includes support for Boltz structures and structures with nucleic acids

"""Reentrant ipSAE scoring for PDB/mmCIF structures and JSON/NPZ confidences."""

import argparse
import json
import math
from dataclasses import dataclass
from itertools import combinations, permutations
from pathlib import Path
from typing import NamedTuple

import numpy as np
from Bio.PDB.kdtrees import KDTree

if __package__:
    from .prediction_io import read_atom_site, read_confidence
    from .utils import score_cutoff, score_report_path, score_sidecars
else:
    from prediction_io import read_atom_site, read_confidence
    from utils import score_cutoff, score_report_path, score_sidecars


NUCLEOTIDES = frozenset("DA DC DT DG A C U G".split())
RESIDUES = NUCLEOTIDES.union("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())
# The N-O cutoff includes both hydrogen bonds (<= 3.5 Å) and salt bridges.
CCC_DISTANCES = {("C", "C"): 5.0, ("N", "O"): 5.5, ("O", "N"): 5.5, ("S", "S"): 2.56}
CCC_PAE_CUTOFF = 4.0


class Atom(NamedTuple):
    index: int
    name: str
    residue: str
    chain: str
    number: int
    xyz: tuple
    b_factor: str | None


def atoms(path):
    """Yield None for each ligand token, retaining its position in the PAE matrix."""
    if path.suffix == ".pdb":
        with path.open() as stream:
            for line in stream:
                if not line.startswith(("ATOM", "HETATM")):
                    continue
                residue = line[17:20].strip()
                if residue == "LIG":
                    yield None
                    continue
                xyz = tuple(float(line[i:i + 8]) for i in (30, 38, 46))
                yield Atom(int(line[6:11]) - 1, line[12:16].strip(), residue, line[21].strip(),
                           int(line[22:26]), xyz, None)
        return
    if path.suffix not in (".cif", ".mmcif"):
        raise ValueError(f"Unsupported structure format: {path}")
    table = read_atom_site(path)
    asym = "auth_asym_id" if "_atom_site.auth_asym_id" in table else "label_asym_id"
    fields = ("id", "label_atom_id", "label_comp_id", asym, "label_seq_id", "Cartn_x", "Cartn_y", "Cartn_z")
    columns = [table["_atom_site." + field] for field in fields]
    factors = table.get("_atom_site.B_iso_or_equiv", [None] * len(columns[0]))
    for serial, name, residue, chain, number, x, y, z, b in zip(*columns, factors, strict=True):
        if number == ".":
            yield None
        else:
            yield Atom(int(serial) - 1, name, residue, chain, int(number), (float(x), float(y), float(z)), b)


@dataclass
class Structure:
    ca: list[Atom]
    cb: list[Atom]
    mask: np.ndarray
    indices: dict
    nucleic: set
    coordinates: np.ndarray
    numbers: np.ndarray
    contact_atoms: list[list[Atom]]


def read_structure(path):
    ca, beta, mask = [], {}, []
    sites = {}
    for atom in atoms(path):
        if atom is None:
            mask.append(False)
            continue
        if atom.name == "CA" or "C1" in atom.name:
            ca.append(atom)
            mask.append(True)
        elif atom.residue not in RESIDUES:
            mask.append(False)
        if atom.name == "CB" or "C3" in atom.name or (atom.residue == "GLY" and atom.name == "CA"):
            beta[atom.chain, atom.number] = atom
        if atom.name.startswith(("C", "N", "O")) or (atom.residue == "CYS" and atom.name == "SG"):
            if not all(map(math.isfinite, atom.xyz)):
                raise ValueError("Invalid coordinates")
            sites.setdefault((atom.chain, atom.number, atom.residue), []).append(atom)
    cb = [beta.get((a.chain, a.number), a) for a in ca]
    contact_atoms = [sites.get((a.chain, a.number, a.residue), []) for a in ca]
    indices = {}
    for i, a in enumerate(ca):
        indices.setdefault(a.chain, []).append(i)
    positions = {chain: np.array(rows) for chain, rows in indices.items()}
    nucleic = {a.chain for a in ca if a.residue in NUCLEOTIDES}
    coords = np.array([a.xyz for a in cb])
    if not np.isfinite(coords).all():
        raise ValueError("Invalid coordinates")
    return Structure(ca, cb, np.array(mask, dtype=bool), positions, nucleic, coords,
                     np.array([a.number for a in ca]), contact_atoms)


@dataclass
class Confidence:
    pae: np.ndarray
    plddt: np.ndarray
    cb_plddt: np.ndarray
    iptm: dict
    boltz: bool = False


def pair_iptm(chains, summary, source):
    """Map chain labels in encounter order, including non-alphabetical input."""
    values = {}
    matrix = summary.get("chain_pair_iptm")
    for (i, a), (j, b) in permutations(enumerate(chains), 2):
        if source == "boltz":
            value = (summary.get("pair_chains_iptm") or {}).get(str(i), {}).get(str(j), 0)
        elif source == "af2":
            value = float(summary.get("iptm", -1))
        elif matrix is None:
            value = None
        elif source == "simplefold2":
            value = matrix.get(a, {}).get(b)
        else:
            value = matrix[i][j]
        values[a, b] = np.nan if value is None else value
    return values


def select_tokens(pae, structure, tokens=None):
    """Map predicted tokens to polymer residues, excluding ligand atoms only when necessary."""
    mask = structure.mask
    positions = [(a.chain, a.number) for a in structure.ca]
    if pae.shape == (len(positions),) * 2 and tokens == positions:
        return pae
    if pae.shape != (len(mask),) * 2:
        raise ValueError("PAE dimensions do not match structure tokens")
    if tokens is not None and [p for p, keep in zip(tokens, mask, strict=True) if keep] != positions:
        raise ValueError("PAE token order does not match structure residues")
    return pae if mask.all() else pae[np.ix_(mask, mask)]


def boltz_confidence(path, plddt_path, structure, summary):
    with np.load(path, allow_pickle=False) as archive:
        pae = select_tokens(archive["pae"], structure)
    if plddt_path is not None and plddt_path.is_file():
        with np.load(plddt_path, allow_pickle=False) as archive:
            raw = archive["plddt"]
        if np.max(raw) <= 1.0:
            raw = 100.0 * raw
        plddt = raw[structure.mask]
    else:
        plddt = np.zeros(len(structure.ca))
    return Confidence(pae, plddt, plddt, pair_iptm(structure.indices, summary, "boltz"), boltz=True)


def token_confidence(path, structure, summary):
    simplefold = path.suffix == ".npz"
    if simplefold:
        with np.load(path, allow_pickle=False) as archive:
            data = {k: archive[k] for k in ("pae", "token_chain_ids", "token_res_ids")}
    else:
        data = read_confidence(path)
    tokens = None
    if "token_chain_ids" in data or "token_res_ids" in data:
        tokens = list(zip(data["token_chain_ids"], data["token_res_ids"], strict=True))
    pae = select_tokens(np.asarray(data["pae"]), structure, tokens)
    if "atom_plddts" in data:
        values = np.asarray(data["atom_plddts"])
        plddt, cb = (values[[a.index for a in sites]] for sites in (structure.ca, structure.cb))
    elif simplefold or "token_plddts" in data:
        plddt, cb = (np.array([a.b_factor for a in sites], dtype=float) for sites in (structure.ca, structure.cb))
    else:
        plddt = cb = np.zeros(len(structure.ca))
    iptm = pair_iptm(structure.indices, summary, "simplefold2" if simplefold else "af3")
    return Confidence(pae, plddt, cb, iptm)


def read_scores(path, structure_path, structure):
    n = len(structure.ca)
    plddt_path, summary_path = score_sidecars(path)
    if path.suffix == ".json" and structure_path.suffix == ".pdb":
        data = json.loads(path.read_bytes())
        pae = np.asarray(data.get("pae", data.get("predicted_aligned_error")))
        plddt = np.asarray(data.get("plddt", np.zeros(n)))
        result = Confidence(pae, plddt, plddt, pair_iptm(structure.indices, data, "af2"))
    elif path.suffix in (".json", ".npz"):
        summary = json.loads(summary_path.read_bytes()) if summary_path and summary_path.is_file() else {}
        simplefold = path.name.endswith("_pae.npz") and plddt_path is None and structure_path.suffix != ".pdb"
        if path.suffix == ".npz" and not simplefold:
            result = boltz_confidence(path, plddt_path, structure, summary)
        else:
            result = token_confidence(path, structure, summary)
    else:
        raise ValueError(f"Unsupported PAE format: {path}")
    if result.pae.shape != (n, n) or not np.isfinite(result.pae).all() or (result.pae < 0).any():
        raise ValueError("Invalid PAE matrix")
    if any(values.shape != (n,) or not np.isfinite(values).all() for values in (result.plddt, result.cb_plddt)):
        raise ValueError("Invalid pLDDT")
    return result


def ptm_func_vec(x, d0):
    return 1.0 / (1.0 + np.square(np.asarray(x, dtype=np.float64) / d0))


def calc_d0(length, minimum):
    return max(minimum, 1.24 * (float(length) - 15) ** (1.0 / 3.0) - 1.8) if length > 27 else minimum


def distances(left, right):
    """Use two 2-D work arrays instead of materializing an N x M x 3 tensor."""
    squared = np.subtract.outer(left[:, 0], right[:, 0])
    np.square(squared, out=squared)
    for axis in (1, 2):
        delta = np.subtract.outer(left[:, axis], right[:, axis])
        squared += np.square(delta, out=delta)
    return np.sqrt(squared, out=squared)


def residue_contacts(structure, rows, cols):
    """Interactome3D contacts, deduplicated by the two global PAE indices."""
    sites = [(i, atom) for i in rows for atom in structure.contact_atoms[i]]
    if not sites:
        return set()
    tree = KDTree(np.array([atom.xyz for _, atom in sites]), 10)
    radius = max(CCC_DISTANCES.values())
    contacts = set()
    for j in cols:
        for right in structure.contact_atoms[j]:
            for hit in tree.search(np.asarray(right.xyz), radius):
                i, left = sites[hit.index]
                if hit.radius <= CCC_DISTANCES.get((left.name[0], right.name[0]), -1):
                    contacts.add((i, j))
    return contacts


def confident_contact_counts(structure, pae):
    """Use the authors' directed PAE < 4 Å test, sharing geometry across directions."""
    counts = {}
    for a, b in combinations(structure.indices, 2):
        if a in structure.nucleic or b in structure.nucleic:
            counts[a, b] = counts[b, a] = np.nan
            continue
        contacts = residue_contacts(structure, structure.indices[a], structure.indices[b])
        counts[a, b] = sum(1 for i, j in contacts if pae[i, j] < CCC_PAE_CUTOFF)
        counts[b, a] = sum(1 for i, j in contacts if pae[j, i] < CCC_PAE_CUTOFF)
    return counts


def docking_scores(pae, contacts, left, right):
    count = int(contacts.sum())
    if not count:
        return 0.0, 0.0
    interface = np.concatenate((left[contacts.any(axis=1)], right[contacts.any(axis=0)]))
    mean_plddt = interface.mean()
    x = mean_plddt * math.log10(count)
    pdockq = 0.724 / (1 + math.exp(-0.052 * (x - 152.611))) + 0.018
    x = mean_plddt * ptm_func_vec(pae[contacts], 10.0).mean()
    pdockq2 = 1.31 / (1 + math.exp(-0.075 * (x - 84.733))) + 0.005
    return pdockq, pdockq2


def lis(pae, mask):
    return (1 - pae[mask] / 12).mean() if mask.any() else 0.0


def reactifptm(pae, distance, length):
    # Unlike pDockQ and cLIS, reactifpTM excludes contacts at exactly 8 Å.
    close = distance < 8
    counts = close.sum(axis=1)
    active = counts > 0
    if not active.any():
        return 0.0
    d0 = 1.24 * (max(length, 19) - 15) ** (1.0 / 3) - 1.8
    scores = np.sum(ptm_func_vec(pae, d0), axis=1, where=close)
    return (scores[active] / counts[active]).max()


class Scale(NamedTuple):
    score: float
    count: int
    d0: float


@dataclass
class PairScore:
    residue: Scale
    chain: Scale
    domain: Scale
    iptm: float
    iptm_pae: float
    pdockq: float
    pdockq2: float
    lis: float
    clis: float
    react: float
    ccc: int | float
    counts: tuple[int, int, int, int]


def residue_scores(pae, valid, domain_length, minimum):
    """Reduce just one ordered chain pair. No full-complex vectors survive the reduction."""
    n = sum(pae.shape)
    chain_d0 = calc_d0(n, minimum)
    domain_d0 = calc_d0(domain_length, minimum)
    counts = valid.sum(axis=1)
    d0 = np.maximum(minimum, 1.24 * (np.maximum(26.0, counts) - 15) ** (1.0 / 3.0) - 1.8)
    ptm = ptm_func_vec(pae, chain_d0)
    iptm = ptm.mean(axis=1)
    chain, domain, residue = np.zeros((3, len(counts)))
    for i in np.flatnonzero(counts):
        selected = pae[i, valid[i]]
        chain[i] = ptm[i, valid[i]].mean()
        domain[i] = ptm_func_vec(selected, domain_d0).mean()
        residue[i] = ptm_func_vec(selected, d0[i]).mean()
    best = residue.argmax()
    scales = (Scale(residue[best], counts[best], d0[best]), Scale(chain.max(), n, chain_d0),
              Scale(domain.max(), domain_length, domain_d0))
    return scales, (counts, d0, iptm, chain, domain, residue)


def write_residues(stream, a, b, structure, confidence, scales, vectors):
    _, chn, dom = scales
    counts, d0, iptm, chain, domain, residue = vectors
    for k, i in enumerate(structure.indices[a]):
        atom = structure.ca[i]
        stream.write(
            f"{i + 1:<4d}    {a:4}      {b:4}      {atom.number:4d}           {atom.residue:3}        "
            f"{confidence.plddt[i]:8.2f}         {chn.count:5d}  {dom.count:5d}  {counts[k]:5d}  "
            f"{chn.d0:8.3f}  {dom.d0:8.3f}  {d0[k]:8.3f}   {iptm[k]:8.4f}    "
            f"{chain[k]:8.4f}    {domain[k]:8.4f}    {residue[k]:8.4f}\n"
        )


def interface_numbers(mask, numbers, rows, cols):
    return set(numbers[rows[mask.any(axis=1)]].tolist()), set(numbers[cols[mask.any(axis=0)]].tolist())


def score_pair(a, b, structure, confidence, distance, pae_cutoff, dist_cutoff, byres, ccc):
    rows, cols = structure.indices[a], structure.indices[b]
    protein = a not in structure.nucleic and b not in structure.nucleic
    pae = confidence.pae[np.ix_(rows, cols)]
    contacts = distance <= 8
    pdockq, pdockq2 = docking_scores(pae, contacts, confidence.cb_plddt[rows], confidence.cb_plddt[cols])
    confident = pae <= 12
    valid = pae < pae_cutoff
    left, right = interface_numbers(valid, structure.numbers, rows, cols)
    near = interface_numbers(valid & (distance < dist_cutoff), structure.numbers, rows, cols)
    counts = len(left), len(right), len(near[0]), len(near[1])
    scales, vectors = residue_scores(pae, valid, len(left) + len(right), 1.0 if protein else 2.0)
    write_residues(byres, a, b, structure, confidence, scales, vectors)
    result = PairScore(*scales, confidence.iptm[a, b], vectors[2].max(), pdockq, pdockq2, lis(pae, confident),
                       lis(pae, confident & contacts) if protein else np.nan,
                       reactifptm(pae, distance, len(structure.ca)) if protein else np.nan, ccc, counts)
    return result, (left, right)


def combine(forward, reverse, boltz):
    # The original ipSAE report resolves ties using the reverse direction.
    # Each normalization length belongs to the direction that won that metric.
    counts = tuple(max(forward.counts[i], reverse.counts[i ^ 1]) for i in range(4))
    return PairScore(
        max(reverse.residue, forward.residue, key=lambda s: s.score),
        max(reverse.chain, forward.chain, key=lambda s: s.score),
        max(reverse.domain, forward.domain, key=lambda s: s.score),
        max(reverse.iptm, forward.iptm) if boltz else reverse.iptm,
        max(reverse.iptm_pae, forward.iptm_pae), reverse.pdockq, max(reverse.pdockq2, forward.pdockq2),
        (reverse.lis + forward.lis) / 2.0, (reverse.clis + forward.clis) / 2.0,
        # Published CCC uses PAE[chain A, chain B] even when the reverse count is higher.
        max(reverse.react, forward.react), forward.ccc, counts,
    )


def score_line(a, b, pae, dist, kind, s, model):
    res, chn, dom = s.residue, s.chain, s.domain
    left, right, near_left, near_right = s.counts
    return (
        f"{a}    {b}     {pae:3}  {dist:3}  {kind:5} "
        f"{res.score:8.6f}    {chn.score:8.6f}    {dom.score:8.6f}    {s.iptm:5.3f}    {s.iptm_pae:8.6f}    "
        f"{s.pdockq:8.4f}   {s.pdockq2:8.4f}   {s.lis:8.4f}   "
        f"{res.count:5d}  {chn.count:5d}  {dom.count:5d}  {res.d0:6.2f}  {chn.d0:6.2f}  {dom.d0:6.2f}  "
        f"{left:5d}   {right:5d}   {near_left:5d}   {near_right:5d}   "
        f"{s.clis:8.6f}   {math.sqrt(s.lis * s.clis):8.6f}   {s.react:8.6f}   {s.ccc:5}   {model}\n"
    )


COLORS = {'A':'magenta',   'B':'marine',   'C':'lime',        'D':'orange',
            'E':'yellow',    'F':'cyan',     'G':'lightorange', 'H':'pink',
            'I':'deepteal',  'J':'forest',   'K':'lightblue',   'L':'slate',
            'M':'violet',    'N':'arsenic',  'O':'iodine',      'P':'silver',
            'Q':'red',       'R':'sulfur',   'S':'purple',      'T':'olive',
            'U':'palegreen', 'V':'green',    'W':'blue',        'X':'palecyan',
            'Y':'limon',     'Z':'chocolate'}

SCORE_HEADER = (
    "Chn1 Chn2 PAE Dist Type ipSAE ipSAE_d0chn ipSAE_d0dom ipTM_af ipTM_d0chn "
    "pDockQ pDockQ2 LIS n0res n0chn n0dom d0res d0chn d0dom nres1 nres2 dist1 dist2 "
    "cLIS iLIS reactifpTM CCC Model\n"
)
RESIDUE_HEADER = "i   AlignChn ScoredChain  AlignResNum  AlignResType  AlignRespLDDT      n0chn  n0dom  n0res    d0chn     d0dom     d0res   ipTM_pae  ipSAE_d0chn ipSAE_d0dom    ipSAE \n"


def contiguous_ranges(numbers):
    if not numbers:
        return None
    ordered = sorted(numbers)
    ranges = []
    start = end = ordered[0]
    for number in ordered[1:]:
        if number != end + 1:
            ranges.append(str(start) if start == end else f"{start}-{end}")
            start = number
        end = number
    ranges.append(str(start) if start == end else f"{start}-{end}")
    return "+".join(ranges)


def write_summary(out, pml, pairs, boltz, model, pae, dist):
    out.write("\n" + SCORE_HEADER)
    pml.write("# " + SCORE_HEADER)
    for a, b in sorted(pair for pair in pairs if pair[0] < pair[1]):
        for left, right in ((a, b), (b, a)):
            score, (first, second) = pairs[left, right]
            line = score_line(left, right, pae, dist, "asym", score, model)
            out.write(line)
            pml.write("# " + line)
            if left == b:
                combined = combine(pairs[a, b][0], score, boltz)
                line = score_line(a, b, pae, dist, "max", combined, model)
                out.write(line)
                pml.write("# " + line)
            pml.write(f"alias color_{left}_{right}, color gray80, all; "
                      f"color {COLORS.get(left, 'magenta')}, chain  {left} and resi {contiguous_ranges(first)}; "
                      f"color {COLORS.get(right, 'marine')}, chain  {right} and resi {contiguous_ranges(second)}\n\n")
        out.write("\n")


def score_structure(pae_path, structure_path, pae_cutoff, dist_cutoff, prefix=None):
    """Write all three reports. Calls share no mutable state, including across scoring threads."""
    structure = read_structure(structure_path)
    confidence = read_scores(pae_path, structure_path, structure)
    ccc = confident_contact_counts(structure, confidence.pae)
    if prefix is None:
        prefix = score_report_path(structure_path, pae_cutoff, dist_cutoff).with_suffix("")
    pairs = {}
    with open(f"{prefix}_byres.txt", "w", encoding="utf-8") as byres:
        byres.write(RESIDUE_HEADER)
        # For the dominant two-chain case, use one distance matrix for both
        # directions. For many chains bound memory to one block at a time.
        distance = None
        for a, b in permutations(structure.indices, 2):
            if len(structure.indices) == 2 and distance is not None:
                distance = distance.T
            else:
                distance = distances(structure.coordinates[structure.indices[a]], structure.coordinates[structure.indices[b]])
            pairs[a, b] = score_pair(a, b, structure, confidence, distance, pae_cutoff, dist_cutoff, byres, ccc[a, b])
    with open(f"{prefix}.txt", "w", encoding="utf-8") as out, open(f"{prefix}.pml", "w", encoding="utf-8") as pml:
        write_summary(out, pml, pairs, confidence.boltz, str(structure_path.with_suffix("")),
                      score_cutoff(pae_cutoff), score_cutoff(dist_cutoff))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Score a single structure and its confidence file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples\n  python scripts/ipsae.py fold_confidences.json fold.cif 10 10\n"
               "  python scripts/ipsae.py scores.json model.pdb 10 15\n"
               "  python scripts/ipsae.py pae_model.npz model.cif 10 15",
    )
    parser.add_argument("pae", type=Path)
    parser.add_argument("structure", type=Path)
    parser.add_argument("pae_cutoff", type=float)
    parser.add_argument("dist_cutoff", type=float)
    parser.add_argument("prefix", nargs="?", type=Path)
    args = parser.parse_args(argv)
    score_structure(args.pae, args.structure, args.pae_cutoff, args.dist_cutoff, args.prefix)


if __name__ == "__main__":
    main()
