"""Shared helpers for the two-stage ESMFold2 (Biohub/esm) integration.

Stage 1 (``esmfold2-embed``) runs the ESMC 6B PLM and caches per-complex
``lm_hidden_states``; stage 2 (``esmfold2-fold``) loads only the diffusion trunk
and consumes that cache. Splitting the runs keeps the 6B language model and the
structure trunk off the GPU at the same time.

The folded outputs are written in the Boltz/ipSAE directory layout so that
``main.py ipsae`` can score them with zero changes:

    <out>/<name>/<name>.cif
    <out>/<name>/pae_<name>.npz        # key "pae"   [n_token, n_token]  (required)
    <out>/<name>/plddt_<name>.npz      # key "plddt" [n_token]           (0-1, ×100'd by ipsae)
    <out>/<name>/confidence_<name>.json# key "pair_chains_iptm" (+ ptm/iptm)
"""
import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterator, List, Optional

import numpy as np

if __package__:
    from . import config
else:
    import config

logger = logging.getLogger(__name__)


def file_stamp(path: Path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def request_key(**options):
    payload = json.dumps(options, sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()


def cache_hit(marker, key, required):
    """Avoid reading large tensors on resume. Older caches lack parameter records."""
    if not marker.exists():
        if not all(path.is_file() and path.stat().st_size for path in required):
            return False
        logger.warning("Legacy cache without parameter checks: %s", required[0])
        return True
    record = json.loads(marker.read_text())
    if not isinstance(record, dict) or not isinstance(record.get("files"), dict):
        raise ValueError(f"Invalid cache record: {marker}. Use --overwrite to regenerate.")
    if record.get("request") != key:
        raise ValueError(f"Cache inputs or settings changed at {marker}. Choose a new output or use --overwrite.")
    files = record["files"]
    if any(path.name not in files for path in required):
        return False
    for name, stamp in files.items():
        path = marker.parent / name
        if path.name != name or not path.is_file() or file_stamp(path) != stamp or not stamp[0]:
            return False
    return True


def record_cache(marker, key, paths):
    record = {"request": key, "files": {path.name: file_stamp(path) for path in paths}}
    with TemporaryDirectory(dir=marker.parent) as temp:
        staged = Path(temp) / marker.name
        staged.write_text(json.dumps(record) + "\n")
        staged.replace(marker)


def _local_helpers():
    """Import project-local helpers lazily (they pull in biopython/pandas).

    Done inside callers so the pure ipSAE-layout writers below stay importable
    in a minimal environment (numpy only), which the unit tests rely on.
    """
    try:
        from .utils import md5_str, safe_id
        from .to_proteinx_input import collect_a3m_mappings, read_fasta_sequences
    except ImportError:
        _here = Path(__file__).resolve().parent
        if str(_here) not in sys.path:
            sys.path.insert(0, str(_here))
        from utils import md5_str, safe_id
        from to_proteinx_input import collect_a3m_mappings, read_fasta_sequences
    return md5_str, safe_id, collect_a3m_mappings, read_fasta_sequences


def import_esm():
    """Load the existing Transformers backend or the public Biohub backend."""
    try:
        import esm.models.esmfold2 as esmfold2_pkg
        from esm.models.esmfold2 import ESMFold2InputBuilder
        from esm.models.esmfold2.types import MSA, ProteinInput, StructurePredictionInput

        try:
            from transformers import ESMFold2Model
        except ImportError:
            try:
                from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model
            except ImportError:
                from esm.models.esmfold2 import EsmFold2Model as ESMFold2Model
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "ESMFold2 requires the Biohub 'esm' package in a compatible Python environment. "
            "Run `python main.py create --with-esm-python` or provide an existing environment with `--esm-python`.\n"
            f"Underlying import error: {exc}"
        ) from exc

    return {
        "ESMFold2Model": ESMFold2Model,
        "ESMFold2InputBuilder": ESMFold2InputBuilder,
        "MSA": MSA,
        "ProteinInput": ProteinInput,
        "StructurePredictionInput": StructurePredictionInput,
        "pkg": esmfold2_pkg,
    }


def make_builder(api: dict, ccd_cache=None):
    """Construct an ESMFold2InputBuilder, pointing CCD at a local cache if given.

    ``ccd_cache`` is a directory containing ``ccd.pkl`` (the ESMFold2 checkpoint
    dir holds one); passing it avoids an HF download of the 400 MB CCD pickle.
    """
    ESMFold2InputBuilder = api["ESMFold2InputBuilder"]
    return ESMFold2InputBuilder(ccd_cache=Path(ccd_cache) if ccd_cache else None)


@dataclass
class ComplexSpec:
    """One query×target complex to fold."""

    name: str
    query_id: str
    target_id: str
    query_seq: str
    target_seq: str
    query_msa: Optional[Path]
    target_msa: Optional[Path]


def iter_pairs(
    query_file: Path,
    target_file: Path,
    a3m_dir: Optional[Path],
    use_msa: bool,
) -> Iterator[ComplexSpec]:
    """Yield a :class:`ComplexSpec` for every query×target combination.

    With ``use_msa`` the function attaches the precomputed ``0.a3m`` whenever a
    matching sequence hash exists and silently falls back to single-sequence
    when it does not (the user wants missing-MSA pairs folded, not skipped).
    With ``use_msa=False`` no MSA is attached regardless of availability.
    """
    md5_str, safe_id, collect_a3m_mappings, read_fasta_sequences = _local_helpers()
    a3m_map = {}
    if use_msa:
        if a3m_dir is None:
            raise ValueError("--msa requested but no --a3m-dir was provided")
        a3m_map = collect_a3m_mappings(Path(a3m_dir))
        logger.info("Found %d MSA entries", len(a3m_map))

    queries = read_fasta_sequences(Path(query_file))
    targets = read_fasta_sequences(Path(target_file))
    if not queries or not targets:
        raise ValueError("Query or target FASTA is empty")

    def msa_for(seq: str) -> Optional[Path]:
        if not use_msa:
            return None
        path = a3m_map.get(md5_str(seq))
        if path is None:
            return None
        a3m = Path(path) / config.A3M_FILENAME
        return a3m if a3m.exists() else None

    pair_count = 0
    for query in queries:
        q_seq = str(query.seq)
        q_msa = msa_for(q_seq)
        for target in targets:
            t_seq = str(target.seq)
            pair_count += 1
            t_msa = msa_for(t_seq)
            name = f"complex_{pair_count:04d}_{safe_id(query.id)}_{safe_id(target.id)}"
            if use_msa and (q_msa is None or t_msa is None):
                logger.warning(
                    "%s: missing MSA (query=%s target=%s); folding single-sequence",
                    name,
                    q_msa is not None,
                    t_msa is not None,
                )
            yield ComplexSpec(
                name=name,
                query_id=str(query.id),
                target_id=str(target.id),
                query_seq=q_seq,
                target_seq=t_seq,
                query_msa=q_msa,
                target_msa=t_msa,
            )


def build_spi(spec: ComplexSpec, api: dict, max_msa_sequences: int = config.ESMFOLD2_MAX_MSA_SEQUENCES):
    """Build a two-chain ``StructurePredictionInput`` (chains A and B)."""
    ProteinInput = api["ProteinInput"]
    StructurePredictionInput = api["StructurePredictionInput"]
    MSA = api["MSA"]

    def make_chain(chain_id: str, seq: str, msa_path: Optional[Path]):
        msa = None
        if msa_path is not None:
            msa = MSA.from_a3m(
                str(msa_path),
                remove_insertions=True,
                max_sequences=max_msa_sequences,
            )
        return ProteinInput(id=chain_id, sequence=seq, msa=msa)

    return StructurePredictionInput(
        sequences=[
            make_chain("A", spec.query_seq, spec.query_msa),
            make_chain("B", spec.target_seq, spec.target_msa),
        ]
    )


# --- embed cache (stage 1 -> stage 2) -------------------------------------

def save_embed_cache(
    path: Path,
    *,
    features: dict,
    lm_hidden_states,
    chain_infos: list,
    spec: ComplexSpec,
) -> None:
    """Persist a complex's stage-1 artifacts to a single ``.pt`` file (CPU)."""
    import torch

    cpu_features = {
        k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
        for k, v in features.items()
    }
    # lm_hidden_states is [1, L, 81, 2560] and dominates cache size (~400 MB
    # fp32); store bf16 (folding runs under bf16 autocast anyway) to halve it.
    payload = {
        "features": cpu_features,
        "lm_hidden_states": lm_hidden_states.detach().to(torch.bfloat16).cpu(),
        "chain_infos": chain_infos,
        "name": spec.name,
        "query_id": spec.query_id,
        "target_id": spec.target_id,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        torch.save(payload, staged)
        staged.replace(path)


def load_embed_cache(path: Path, device) -> dict:
    """Load a stage-1 ``.pt`` file and move its tensors onto ``device``."""
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    features = {
        k: (v.to(device) if isinstance(v, torch.Tensor) else v)
        for k, v in payload["features"].items()
    }
    payload["features"] = features
    payload["lm_hidden_states"] = payload["lm_hidden_states"].to(device)
    return payload


# --- ipSAE output layout ---------------------------------------------------

def _pair_chains_iptm_to_dict(arr: Optional[np.ndarray]) -> Optional[dict]:
    if arr is None:
        return None
    arr = np.asarray(arr)
    if arr.ndim != 2:
        return None
    return {
        str(i): {str(j): float(arr[i, j]) for j in range(arr.shape[1])}
        for i in range(arr.shape[0])
    }


def write_ipsae_files(
    out_root: Path,
    name: str,
    *,
    cif_str: str,
    pae: np.ndarray,
    plddt: Optional[np.ndarray] = None,
    pair_chains_iptm: Optional[np.ndarray] = None,
    ptm: Optional[float] = None,
    iptm: Optional[float] = None,
) -> Path:
    """Write the Boltz/ipSAE per-complex directory. Pure: takes only primitives.

    Returns the complex directory. ``pae`` is required (ipSAE exits without it);
    ``plddt``/confidence are optional and degrade gracefully on the ipSAE side.
    """
    if pae is None:
        raise ValueError(f"{name}: PAE matrix is required for the ipSAE layout")

    complex_dir = out_root / name
    complex_dir.mkdir(parents=True, exist_ok=True)

    (complex_dir / config.BOLTZ_STRUCTURE_PATTERN.format(name=name)).write_text(cif_str)

    np.savez_compressed(complex_dir / config.BOLTZ_PAE_PATTERN.format(name=name), pae=np.asarray(pae, dtype=np.float32))

    if plddt is not None:
        np.savez_compressed(
            complex_dir / config.BOLTZ_PLDDT_PATTERN.format(name=name), plddt=np.asarray(plddt, dtype=np.float32)
        )

    confidence: dict[str, Any] = {}
    if ptm is not None:
        confidence["ptm"] = float(ptm)
    if iptm is not None:
        confidence["iptm"] = float(iptm)
    pair_dict = _pair_chains_iptm_to_dict(pair_chains_iptm)
    if pair_dict is not None:
        confidence["pair_chains_iptm"] = pair_dict
    if confidence:
        (complex_dir / config.BOLTZ_CONFIDENCE_PATTERN.format(name=name)).write_text(json.dumps(confidence, indent=2))

    return complex_dir


def _to_numpy(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def write_result_layout(out_root: Path, name: str, result) -> Path:
    """Adapter: extract primitives from a ``MolecularComplexResult`` and write.

    Kept thin (and separate from :func:`write_ipsae_files`) so the file-format
    contract can be unit-tested without importing esm or touching a GPU.
    """
    pae = _to_numpy(result.pae)
    if pae is None:
        raise ValueError(
            f"{name}: model returned no PAE; ipSAE cannot score this complex"
        )
    plddt = _to_numpy(getattr(result, "plddt", None))
    return write_ipsae_files(
        out_root,
        name,
        cif_str=result.complex.to_mmcif(),
        pae=pae,
        plddt=plddt,
        pair_chains_iptm=_to_numpy(getattr(result, "pair_chains_iptm", None)),
        ptm=getattr(result, "ptm", None),
        iptm=getattr(result, "iptm", None),
    )


__all__ = [
    "ComplexSpec",
    "import_esm",
    "make_builder",
    "iter_pairs",
    "build_spi",
    "save_embed_cache",
    "load_embed_cache",
    "write_ipsae_files",
    "write_result_layout",
]
