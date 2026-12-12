"""Extract the protein chains and reference coordinates of one deposited complex."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import gemmi


AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWYX")


@dataclass(frozen=True)
class Reference:
    chains: tuple[str, ...]
    sequences: tuple[str, ...]
    sources: tuple[str, ...]

    @property
    def labels(self) -> tuple[str, ...]:
        labels = []
        for index in range(1, len(self.chains) + 1):
            label = ""
            while index:
                index, letter = divmod(index - 1, 26)
                label = chr(ord("A") + letter) + label
            labels.append(label)
        return tuple(labels)


def residue_letter(name: str) -> str:
    letter = gemmi.find_tabulated_residue(gemmi.Entity.first_mon(name)).one_letter_code.upper()
    return letter if letter in AMINO_ACIDS else "X"


def extract_reference(path: Path, requested: list[str] | None) -> tuple[Reference, gemmi.Structure]:
    fmt = gemmi.CoorFormat.Pdb if path.suffix.lower() == ".pdb" else gemmi.CoorFormat.Mmcif
    document = gemmi.cif.Document()
    structure = gemmi.read_structure(str(path), format=fmt, save_doc=document)
    if not len(structure):
        raise ValueError("Reference contains no coordinate models")
    polymer_codes = {}
    if document:
        tags = ["entity_id", "?pdbx_seq_one_letter_code_can", "?pdbx_seq_one_letter_code"]
        for row in document[0].find("_entity_poly.", tags):
            for col in (1, 2):
                if row.has(col) and row.str(col):
                    polymer_codes[row.str(0)] = "".join(row.str(col).split()).upper()
                    break
    structure.setup_entities()
    polymers = []
    for chain in structure[0]:
        for span in chain.subchains():
            entity = structure.get_entity_of(span)
            if entity is None or entity.entity_type != gemmi.EntityType.Polymer:
                continue
            kind = entity.polymer_type
            if kind == gemmi.PolymerType.Unknown:
                kind = span.check_polymer_type()
            if kind not in (gemmi.PolymerType.PeptideL, gemmi.PolymerType.PeptideD):
                continue
            polymers.append((chain.name, span, entity))

    author_counts = Counter(author for author, _, _ in polymers)
    proteins = {}
    for author, span, entity in polymers:
        name = author if author_counts[author] == 1 else f"{author}[{span.subchain_id()}]"
        if name in proteins:
            raise ValueError(f"Ambiguous polymer identifier {name!r} in {path.name}")
        proteins[name] = span, entity

    ids = list(proteins) if requested is None else requested
    if len(ids) < 2 or len(set(ids)) != len(ids) or any(chain not in proteins for chain in ids):
        available = ", ".join(repr(chain) for chain in proteins) or "none"
        raise ValueError(f"DockQ requires at least two distinct protein chains. Available author chain IDs: {available}")

    # Internal labels follow the order in the model input. Reports keep the original identifiers.
    native = gemmi.Structure()
    native.name = "reference"
    model = gemmi.Model(1)
    sequences, sources = [], []
    for chain_id in ids:
        span, entity = proteins[chain_id]
        code = polymer_codes.get(entity.name, "")
        if code.isascii() and code.isalpha():
            declared = "".join(c if c in AMINO_ACIDS else "X" for c in code)
        else:
            names = entity.full_sequence or gemmi.expand_one_letter_sequence(code, gemmi.ResidueKind.AA)
            declared = "".join(residue_letter(name) for name in names)
        sequences.append(declared or "".join(residue_letter(res.name) for res in span.first_conformer()))
        sources.append("polymer" if declared else "coordinates")
    ref = Reference(tuple(ids), tuple(sequences), tuple(sources))
    for chain_id, label in zip(ref.chains, ref.labels):
        span, _ = proteins[chain_id]
        chain = gemmi.Chain(label)
        for index, residue in enumerate(span.first_conformer(), 1):
            copy = residue.clone()
            copy.name = gemmi.expand_one_letter(residue_letter(residue.name), gemmi.ResidueKind.AA)
            copy.het_flag = "A"
            copy.subchain = label
            copy.entity_id = label
            copy.seqid = gemmi.SeqId(index, " ")
            copy.label_seq = index
            copy.remove_hydrogens()
            chain.add_residue(copy)
        model.add_chain(chain)
    native.add_model(model)
    return ref, native
