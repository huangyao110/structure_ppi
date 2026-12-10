"""Stage 1 of ESMFold2: run the ESMC 6B PLM and cache per-complex embeddings.

For every query×target pair this builds the model input, runs the language
model once to produce ``lm_hidden_states`` ``[1, L, 81, D]``, and writes a
``<name>.pt`` cache that :mod:`esmfold2_fold` consumes. The diffusion trunk is
never touched here, so this stage only needs the 6B ESMC weights resident.
"""
import argparse
import logging
import sys
from pathlib import Path

try:
    from . import config
    from .esmfold2_common import (
        import_esm,
        make_builder,
        iter_pairs,
        build_spi,
        save_embed_cache,
    )
except ImportError:
    _here = Path(__file__).resolve().parent
    if str(_here) not in sys.path:
        sys.path.insert(0, str(_here))
    import config
    from esmfold2_common import (
        import_esm,
        make_builder,
        iter_pairs,
        build_spi,
        save_embed_cache,
    )

logger = logging.getLogger(__name__)


def run_embed(
    query_file: Path,
    target_file: Path,
    output_dir: Path,
    model_path: str,
    esmc_path: str | None,
    ccd_cache: str | None,
    a3m_dir: Path | None,
    use_msa: bool,
    seed: int | None,
    device: str,
    esmc_precision: str,
    max_msa_sequences: int,
    overwrite: bool,
) -> int:
    import torch

    api = import_esm()
    ESMFold2Model = api["ESMFold2Model"]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load the trunk first, move to device, then load ESMC from a local dir so
    # the run stays offline (config.esmc_id would otherwise pull 24 GB from HF).
    logger.info("Loading ESMFold2 trunk from %s", model_path)
    model = ESMFold2Model.from_pretrained(model_path, load_esmc=False)
    model = model.to(device).eval()
    esmc_src = esmc_path or model.config.esmc_id
    logger.info("Loading ESMC (%s) precision=%s", esmc_src, esmc_precision)
    model.load_esmc(esmc_src, precision=esmc_precision)
    builder = make_builder(api, ccd_cache or model_path)

    specs = list(iter_pairs(query_file, target_file, a3m_dir, use_msa))
    logger.info("Embedding %d complexes -> %s", len(specs), output_dir)

    done = 0
    for spec in specs:
        cache_path = output_dir / f"{spec.name}{config.EMBED_CACHE_SUFFIX}"
        if cache_path.exists() and not overwrite:
            logger.info("skip (cached): %s", spec.name)
            done += 1
            continue
        try:
            spi = build_spi(spec, api, max_msa_sequences=max_msa_sequences)
            features, chain_infos = builder.prepare_input(
                spi, seed=seed, device=model.device
            )
            with torch.no_grad():
                lm_hidden_states = model._compute_lm_hidden_states(
                    features["input_ids"],
                    features["asym_id"],
                    features["residue_index"],
                    features["mol_type"],
                    features["token_attention_mask"],
                )
            save_embed_cache(
                cache_path,
                features=features,
                lm_hidden_states=lm_hidden_states,
                chain_infos=chain_infos,
                spec=spec,
            )
            done += 1
            logger.info("embedded %s (L=%d)", spec.name, lm_hidden_states.shape[1])
        except Exception as exc:  # keep going across the batch
            logger.error("FAILED %s: %s", spec.name, exc)

    logger.info("Stage 1 complete: %d/%d complexes cached", done, len(specs))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="ESMFold2 stage 1: compute & cache ESMC embeddings per complex"
    )
    parser.add_argument("-q", "--query", required=True, help="Query FASTA")
    parser.add_argument("-t", "--target", required=True, help="Target FASTA")
    parser.add_argument(
        "-o", "--output", required=True, help="Embedding cache output directory"
    )
    parser.add_argument(
        "-m", "--model", required=True,
        help="ESMFold2 trunk checkpoint dir or HF id (from_pretrained)",
    )
    parser.add_argument(
        "--esmc", default=None,
        help="Local ESMC-6B dir (default: config.esmc_id, which pulls from HF)",
    )
    parser.add_argument(
        "--ccd", default=None,
        help="Dir containing ccd.pkl (default: the --model dir)",
    )
    parser.add_argument(
        "-a3m", "--a3m-dir", default=None,
        help="Root of precomputed MSA dirs (0.a3m); used when --msa",
    )
    msa_group = parser.add_mutually_exclusive_group()
    msa_group.add_argument(
        "--msa", dest="use_msa", action="store_true", default=True,
        help="Attach MSA when a matching 0.a3m exists (default)",
    )
    msa_group.add_argument(
        "--no-msa", dest="use_msa", action="store_false",
        help="Force single-sequence (ignore MSA)",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=config.ESMFOLD2_DEVICE)
    parser.add_argument("--esmc-precision", default=config.ESMFOLD2_PRECISION)
    parser.add_argument("--max-msa-sequences", type=int, default=config.ESMFOLD2_MAX_MSA_SEQUENCES)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    return run_embed(
        query_file=Path(args.query),
        target_file=Path(args.target),
        output_dir=Path(args.output),
        model_path=args.model,
        esmc_path=args.esmc,
        ccd_cache=args.ccd,
        a3m_dir=args.a3m_dir,
        use_msa=args.use_msa,
        seed=args.seed,
        device=args.device,
        esmc_precision=args.esmc_precision,
        max_msa_sequences=args.max_msa_sequences,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    raise SystemExit(main())
