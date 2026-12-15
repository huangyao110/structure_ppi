"""Validation and provenance for protein-only inference artifacts."""

import json
import math
from pathlib import Path

if __package__:
    from . import config
    from .utils import file_sha256
else:
    import config
    from utils import file_sha256


def artifact_digests(directory):
    result = {}
    for name in (config.STRUCTURE_CIF, config.CONFIDENCE_FILENAME, config.CONFIDENCE_SUMMARY_FILENAME):
        path = directory / name
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or invalid output {path}")
        result[name] = file_sha256(path)
    return result


def file_identity(path: Path):
    """Detect in-place edits and file replacements without rehashing GBs per seed."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino]


def weight_identity(model, weights):
    names = config.MODELS[model].weight_files
    identities = {name: file_identity(weights / name) for name in names}
    for name in names:
        raw = weights / (name + ".raw")
        if (raw / "done").is_file():
            for path in sorted(raw.iterdir()):
                identities[str(path.relative_to(weights))] = file_identity(path)
    return identities


def structure_positions(path, sequences):
    """Check coordinates and map the emitted protein C-alpha atoms to the requested chains."""
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    from Bio.SeqUtils import seq1

    try:
        table = MMCIF2Dict(str(path))
        asym = "auth_asym_id" if "_atom_site.auth_asym_id" in table else "label_asym_id"
        fields = (asym, "label_atom_id", "label_comp_id", "label_seq_id", "Cartn_x", "Cartn_y", "Cartn_z")
        atoms = zip(*(table["_atom_site." + key] for key in fields), strict=True)
        chains = {}
        positions = []
        atom_chains = []
        for chain, name, residue, number, x, y, z in atoms:
            if not all(math.isfinite(float(v)) for v in (x, y, z)):
                raise ValueError("nonfinite coordinates")
            atom_chains.append(chain)
            if name == "CA":
                chains.setdefault(chain, []).append(seq1(residue))
                positions.append((chain, int(number)))
        if (tuple("".join(seq) for seq in chains.values()) != tuple(sequences)
                or len(set(positions)) != len(positions) or set(atom_chains) != set(chains)):
            raise ValueError("incomplete or mismatched chains")
        return positions, atom_chains
    except (KeyError, TypeError, IndexError, StopIteration, OverflowError, ValueError) as exc:
        raise ValueError(f"Invalid protein structure {path}: {exc}") from exc


def validate_prediction(directory, sequences):
    positions, atom_chains = structure_positions(directory / config.STRUCTURE_CIF, sequences)
    n = len(positions)

    def valid(value, high=math.inf):
        return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= high

    try:
        summary = json.loads((directory / config.CONFIDENCE_SUMMARY_FILENAME).read_text())
        metrics = [summary[k] for k in ("iptm", "ptm") if isinstance(summary, dict) and summary.get(k) is not None]
        if not metrics or not all(valid(m, 1) for m in metrics):
            raise ValueError("missing or invalid confidence summary")
        data = json.loads((directory / config.CONFIDENCE_FILENAME).read_text())
        if not isinstance(data, dict):
            raise ValueError("invalid confidence object")
        pae = data["pae"]
        if not isinstance(pae, list) or len(pae) != n or any(
                not isinstance(r, list) or len(r) != n or not all(map(valid, r)) for r in pae):
            raise ValueError("invalid PAE matrix")
        tokens = list(zip(data["token_chain_ids"], data["token_res_ids"], strict=True))
        if tokens != positions or data.get("atom_chain_ids", atom_chains) != atom_chains:
            raise ValueError("confidence order does not match structure")
        if "atom_plddts" not in data and "token_plddts" not in data:
            raise ValueError("missing pLDDT")
        for key, size in (("atom_plddts", len(atom_chains)), ("token_plddts", n)):
            if key in data and (len(data[key]) != size or not all(valid(v, 100) for v in data[key])):
                raise ValueError(f"invalid {key}")
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError(f"Invalid confidence output in {directory}: {exc}") from exc
