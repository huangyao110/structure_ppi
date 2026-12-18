"""Validation and provenance for protein-only inference artifacts."""

import json
import math
import shutil
from pathlib import Path
from typing import Annotated, Any

try:
    import msgspec
except ImportError:  # Existing source checkouts can still use the standard decoder.
    msgspec = None

if __package__:
    from . import config
    from .utils import file_sha256
else:
    import config
    from utils import file_sha256


def artifact_digests(directory, output_format=None):
    result = {}
    names = ((config.CONTACT_FILENAME,) if output_format == "contacts" else
             (config.STRUCTURE_CIF, config.CONFIDENCE_FILENAME, config.CONFIDENCE_SUMMARY_FILENAME))
    for name in names:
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


def weight_identity(model, weights, checkpoint=None, backend=None):
    if backend and backend.get("name") == "esm-python":
        files = {}
        sources = config.esm_sources(weights, backend["model"], backend["esmc"], backend["ccd"])
        for key, source in zip(("model", "esmc", "ccd"), sources):
            value = source or {"esmc": "biohub/ESMC-6B", "ccd": "biohub/ESMFold2"}.get(key)
            if value:
                directory = Path(value)
                if not directory.is_dir():
                    directory = config.hub_snapshot(weights, value)
                    if directory is None:
                        continue
                if directory.is_dir():
                    for path in sorted(directory.iterdir()):
                        if (path.name == "ccd.pkl" if key == "ccd" else path.suffix in (".safetensors", ".bin", ".json")):
                            files[str(path)] = file_identity(path)
        return files
    if config.MODELS[model].backend == "simplefold2":
        # Apple's downloader refreshes metadata at startup. Track the actual shards.
        name = checkpoint or config.MODELS[model].checkpoint
        structure = Path(name).expanduser()
        if not structure.is_dir():
            structure = weights / name
        folders = [structure, weights / "simplefold2_confidence"]
        for key, (repo, revision) in config.SF2_LANGUAGE_MODELS.items():
            folder = Path(backend[key]) if backend and backend.get(key) else config.hub_snapshot(weights, repo, revision)
            if folder is not None:
                folders.append(folder)
        return {str(path): file_identity(path) for folder in folders for path in sorted(folder.glob("*.safetensors"))}
    names = config.MODELS[model].weight_files
    identities = {name: file_identity(weights / name) for name in names}
    for name in names:
        raw = weights / (name + ".raw")
        if (raw / "done").is_file():
            for path in sorted(raw.iterdir()):
                identities[str(path.relative_to(weights))] = file_identity(path)
    return identities


def read_atom_site(path):
    """Read just the atom table, with the same column names as Bio.PDB's writer."""
    try:
        import gemmi
    except ImportError:
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict

        return MMCIF2Dict(str(path))
    try:
        block = gemmi.cif.read_file(str(path)).sole_block()
        columns = block.get_mmcif_category("_atom_site.")
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Invalid mmCIF {path}: {exc}") from exc
    # Gemmi decodes '.' as False. Never let float(False) turn a missing
    # coordinate into a real zero. Preserve '?' and '.' for external ligands.
    return {"_atom_site." + key: [v if isinstance(v, str) else "." if v is False else "?" for v in values]
            for key, values in columns.items()}


def structure_positions(path, sequences, *, table=None):
    """Check coordinates and map the emitted protein C-alpha atoms to the requested chains."""
    from Bio.SeqUtils import seq1

    try:
        if table is None:
            table = read_atom_site(path)
        asym = "auth_asym_id" if "_atom_site.auth_asym_id" in table else "label_asym_id"
        fields = (asym, "label_atom_id", "label_comp_id", "label_seq_id", "Cartn_x", "Cartn_y", "Cartn_z")
        atoms = zip(*(table["_atom_site." + key] for key in fields), strict=True)
        chains, letters = {}, {}
        positions = []
        atom_chains = []
        for chain, name, residue, number, x, y, z in atoms:
            if not all(math.isfinite(float(v)) for v in (x, y, z)):
                raise ValueError("nonfinite coordinates")
            atom_chains.append(chain)
            if name == "CA":
                if residue not in letters:
                    letters[residue] = seq1(residue)
                chains.setdefault(chain, []).append(letters[residue])
                positions.append((chain, int(number)))
        if (tuple("".join(seq) for seq in chains.values()) != tuple(sequences)
                or len(set(positions)) != len(positions) or set(atom_chains) != set(chains)):
            raise ValueError("incomplete or mismatched chains")
        return positions, atom_chains
    except (KeyError, TypeError, IndexError, StopIteration, OverflowError, ValueError) as exc:
        raise ValueError(f"Invalid protein structure {path}: {exc}") from exc


if msgspec is not None:
    class _Confidence(msgspec.Struct):
        # Check every PAE number while decoding. Skip unused fields, in
        # particular the second N x N matrix (contact_probs) emitted by EF2.
        pae: list[list[Annotated[float, msgspec.Meta(ge=0)]]]
        token_chain_ids: Any
        token_res_ids: Any
        atom_chain_ids: Any = msgspec.UNSET
        atom_plddts: Any = msgspec.UNSET
        token_plddts: Any = msgspec.UNSET


def read_confidence(path, n=None):
    """Skip unused AF3 matrices. Publication also requires an exact token count."""
    raw = path.read_bytes()
    if msgspec is not None:
        try:
            record = msgspec.json.decode(raw, type=_Confidence)
        except msgspec.DecodeError:
            # Preserve the existing field-specific errors and legacy JSON support.
            pass
        else:
            if n is not None and (len(record.pae) != n or any(len(row) != n for row in record.pae)):
                raise ValueError("invalid PAE matrix")
            return {k: v for k, v in msgspec.structs.asdict(record).items() if v is not msgspec.UNSET}

    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("invalid confidence object")
    if n is None:
        return data
    pae = data["pae"]
    if not isinstance(pae, list) or len(pae) != n or any(
            not isinstance(r, list) or len(r) != n or not all(map(_valid, r)) for r in pae):
        raise ValueError("invalid PAE matrix")
    return data


def _valid(value, high=math.inf):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= high


def validate_prediction(directory, sequences, *, table=None):
    positions, atom_chains = structure_positions(directory / config.STRUCTURE_CIF, sequences, table=table)
    n = len(positions)

    try:
        summary = json.loads((directory / config.CONFIDENCE_SUMMARY_FILENAME).read_text())
        metrics = [summary[k] for k in ("iptm", "ptm") if isinstance(summary, dict) and summary.get(k) is not None]
        if not metrics or not all(_valid(m, 1) for m in metrics):
            raise ValueError("missing or invalid confidence summary")
        data = read_confidence(directory / config.CONFIDENCE_FILENAME, n)
        tokens = list(zip(data["token_chain_ids"], data["token_res_ids"], strict=True))
        if tokens != positions or data.get("atom_chain_ids", atom_chains) != atom_chains:
            raise ValueError("confidence order does not match structure")
        if "atom_plddts" not in data and "token_plddts" not in data:
            raise ValueError("missing pLDDT")
        for key, size in (("atom_plddts", len(atom_chains)), ("token_plddts", n)):
            if key in data and (len(data[key]) != size or not all(_valid(v, 100) for v in data[key])):
                raise ValueError(f"invalid {key}")
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError(f"Invalid confidence output in {directory}: {exc}") from exc


def write_token_prediction(destination, structure, summary, pae, plddt, chain_ids, residue_ids):
    """Write a dense confidence matrix in the standard format without duplicating it in memory."""
    import numpy as np

    if pae.shape != (len(plddt), len(plddt)):
        raise ValueError("PAE dimensions do not match structure")
    destination.mkdir()
    shutil.copyfile(structure, destination / config.STRUCTURE_CIF)
    (destination / config.CONFIDENCE_SUMMARY_FILENAME).write_text(json.dumps(summary) + "\n", encoding="utf-8")
    # Write one PAE row at a time to avoid a second full matrix of Python numbers.
    with (destination / config.CONFIDENCE_FILENAME).open("wb") as stream:
        stream.write(b'{"pae":[')
        for i, row in enumerate(pae):
            if i:
                stream.write(b",")
            if msgspec is None:
                stream.write(json.dumps(row.tolist(), allow_nan=False, separators=(",", ":")).encode())
            else:
                # msgspec encodes non-finite values as null. Reject them here.
                if not np.isfinite(row).all():
                    raise ValueError("nonfinite PAE")
                stream.write(msgspec.json.encode(row.tolist()))
        stream.write(b'],"token_chain_ids":' + json.dumps(chain_ids).encode())
        stream.write(b',"token_res_ids":' + json.dumps(residue_ids).encode())
        stream.write(b',"token_plddts":' + json.dumps(plddt, allow_nan=False).encode() + b"}\n")


def read_pdb(path):
    from Bio.PDB import PDBParser
    from Bio.PDB.PDBExceptions import PDBConstructionException

    try:
        return PDBParser(PERMISSIVE=False, QUIET=True).get_structure(config.STRUCTURE_STEM, path)
    except (PDBConstructionException, IndexError) as exc:
        # A truncated ATOM line can fail while Bio.PDB indexes fixed-width fields.
        raise ValueError(f"Invalid PDB: {exc}") from exc


def prepare_structure(result, output_format, sequences, table):
    structure_name = f"{config.STRUCTURE_STEM}.{output_format}"
    for filename in (structure_name, config.CONFIDENCE_FILENAME, config.CONFIDENCE_SUMMARY_FILENAME):
        path = result / filename
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Inference backend did not write {filename}")
    if output_format == "pdb":
        from Bio.PDB import MMCIFIO

        structure = read_pdb(result / structure_name)
        if not any(structure.get_atoms()):
            raise RuntimeError("CUDA runner wrote a PDB without atoms")
        writer = MMCIFIO()
        writer.set_structure(structure)
        writer.save(str(result / config.STRUCTURE_CIF))
        # MMCIFIO retains the exact formatted atom columns it just wrote. Native
        # CIFs and previously published files still go through the file parser.
        table = getattr(writer, "dic", None)
    validate_prediction(result, sequences, table=table)


def publish_prediction(result: Path, target: Path, prediction_info: dict, sequences, *, table=None) -> float | None:
    """Publish validated artifacts and return the maximum already computed for a contact map."""
    spec = config.MODELS[prediction_info["model"]]
    output_format = prediction_info.get("output_format", spec.output_format)
    contact_max = None
    if output_format == "contacts":
        if __package__:
            from .contact_maps import validate_contacts
        else:
            from contact_maps import validate_contacts
        contact_max = validate_contacts(result, sequences)
    else:
        prepare_structure(result, output_format, sequences, table)
    # First use may have downloaded weights since planning.
    record = {**prediction_info, "artifacts": artifact_digests(result, output_format),
              "weights": weight_identity(prediction_info["model"], Path(prediction_info["weights_dir"]),
                                         prediction_info["checkpoint"], prediction_info.get("backend"))}
    (result / config.PREDICTION_FILENAME).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    result.rename(target)
    return contact_max
