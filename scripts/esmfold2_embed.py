"""Stage 1 of ESMFold2: run the ESMC 6B PLM and cache per-complex embeddings.

For every query×target pair this builds the model input, runs the language
model once to produce ``lm_hidden_states`` ``[1, L, 81, D]``, and writes a
``<name>.pt`` cache that :mod:`esmfold2_fold` consumes. The folding trunk stays on the CPU during embedding with the Biohub backend.
"""
import argparse
import logging
import os
import sys
from pathlib import Path

try:
    from . import config
    from .esmfold2_common import (
        cache_hit, file_stamp, record_cache, request_key,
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
        cache_hit, file_stamp, record_cache, request_key,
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
    *,
    specs=None,
    completed=None,
) -> int:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = None
    total = done = 0
    if specs is None:
        specs = iter_pairs(query_file, target_file, a3m_dir, use_msa)
    for spec in specs:
        total += 1
        cache_path = output_dir / f"{spec.name}{config.EMBED_CACHE_SUFFIX}"
        marker = cache_path.with_suffix(cache_path.suffix + ".cache-key")
        try:
            if completed is not None:
                # The integrated backend keys its files by content, including weights and all chains.
                key = spec.name
            else:
                key = request_key(model=model_path, esmc=esmc_path, ccd=ccd_cache, precision=esmc_precision,
                              seed=seed, max_msa=max_msa_sequences, query=spec.query_seq, target=spec.target_seq,
                              msa=[(p.resolve(), file_stamp(p)) if p else None
                                   for p in (spec.query_msa, spec.target_msa)])
            if not overwrite and (completed is None or marker.is_file()) and cache_hit(marker, key, [cache_path]):
                if completed is not None:
                    completed.add(spec.name)
                logger.info("skip (cached): %s", spec.name)
                done += 1
                continue
        except (OSError, ValueError, KeyError) as exc:
            logger.error("FAILED %s: %s", spec.name, exc)
            continue
        if model is None:
            import torch

            api = import_esm()
            logger.info("Loading ESMFold2 on CPU from %s", model_path)
            revision = config.ESM_PYTHON_REVISIONS.get(model_path)
            options = {"revision": revision} if revision else {}
            model = api["ESMFold2Model"].from_pretrained(model_path, load_esmc=False, **options).eval()
            esmc_src = esmc_path or model.config.esmc_id
            logger.info("Loading ESMC (%s) precision=%s", esmc_src, esmc_precision)
            model.load_esmc(esmc_src, precision=esmc_precision)
            language_model = getattr(model, "_esmc", None)
            if language_model is not None:
                language_model.to(device)
            elif str(model.device) != str(device):
                # Some older esm packages expose only the composite model.
                logger.warning("ESMC is not separately accessible. Moving the composite model to %s", device)
                model.to(device)
            builder = make_builder(api, ccd_cache or (model_path if Path(model_path).is_dir() else None))
        features = chain_infos = lm_hidden_states = None
        failed = False
        try:
            spi = build_spi(spec, api, max_msa_sequences=max_msa_sequences)
            features, chain_infos = builder.prepare_input(
                spi, seed=seed, device=device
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
            record_cache(marker, key, [cache_path])
            if completed is not None:
                completed.add(spec.name)
            done += 1
            logger.info("embedded %s (L=%d)", spec.name, lm_hidden_states.shape[1])
        except Exception as exc:  # keep going across the batch
            failed = True
            logger.error("FAILED %s: %s", spec.name, exc)
        finally:
            del features, chain_infos, lm_hidden_states
        if failed and torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info("Stage 1 complete: %d/%d complexes cached", done, total)
    return int(done != total)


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
    parser.add_argument("--weights-dir", type=Path, help=config.WEIGHTS_HELP)
    args = parser.parse_args()
    weights = config.weights_dir(args.weights_dir)
    os.environ.update(config.hub_environment(weights))
    args.model, args.esmc, args.ccd = config.esm_sources(weights, args.model, args.esmc, args.ccd)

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
