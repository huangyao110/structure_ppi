"""Stage 2 of ESMFold2: run the diffusion trunk from cached ESMC embeddings.

Loads the model with ``load_esmc=False`` (the 6B PLM stays off the GPU), reads
each stage-1 ``.pt`` cache, runs the structure trunk with the cached
``lm_hidden_states``, and writes the Boltz/ipSAE directory layout that
``main.py score`` scores directly.
"""
import argparse
import logging
import os
import random
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    from . import config
    from .esmfold2_common import (
        cache_hit, file_stamp, record_cache, request_key,
        import_esm,
        make_builder,
        load_embed_cache,
        write_result_layout,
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
        load_embed_cache,
        write_result_layout,
    )

logger = logging.getLogger(__name__)


def _lm_dropout_ctx(pkg, model, lm_dropout):
    """Reuse the processor's dropout context if exposed, else a no-op."""
    ctx = getattr(getattr(pkg, "processor", None), "_lm_dropout_context", None)
    if ctx is not None:
        return ctx(model, lm_dropout)
    return nullcontext()


def run_fold(
    embed_dir: Path,
    output_dir: Path,
    model_path: str,
    ccd_cache: str | None,
    device: str,
    num_loops: int,
    num_sampling_steps: int,
    num_diffusion_samples: int,
    seed: int | None,
    lm_dropout: float,
    chunk_size: int | None,
    overwrite: bool,
    *,
    jobs=None,
) -> int:
    embed_dir = Path(embed_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if jobs is None:
        jobs = [(path, path.stem, seed) for path in sorted(embed_dir.glob(f"*{config.EMBED_CACHE_SUFFIX}"))]
    if not jobs:
        logger.error("No embedding caches (*%s) found in %s", config.EMBED_CACHE_SUFFIX, embed_dir)
        return 1

    logger.info("Folding %d complexes -> %s", len(jobs), output_dir)
    model = None
    done = 0
    for cache_path, name, seed in jobs:
        target = output_dir / name
        required = [target / pattern.format(name=name) for pattern in
                    (config.BOLTZ_STRUCTURE_PATTERN, config.BOLTZ_PAE_PATTERN)]
        marker = target / ".fold.cache-key"
        try:
            key = request_key(model=model_path, ccd=ccd_cache, seed=seed, loops=num_loops,
                              steps=num_sampling_steps, samples=num_diffusion_samples,
                              dropout=lm_dropout, chunk_size=chunk_size,
                              cache=cache_path.resolve(), stamp=file_stamp(cache_path))
            if not overwrite and cache_hit(marker, key, required):
                logger.info("skip (folded): %s", name)
                done += 1
                continue
        except (OSError, ValueError, KeyError) as exc:
            logger.error("FAILED %s: %s", name, exc)
            continue
        if model is None:
            import torch

            api = import_esm()
            pkg = api["pkg"]
            logger.info("Loading ESMFold2 trunk (no ESMC) from %s", model_path)
            revision = config.ESM_PYTHON_REVISIONS.get(model_path)
            options = {"revision": revision} if revision else {}
            model = api["ESMFold2Model"].from_pretrained(model_path, load_esmc=False, **options).to(device).eval()
            if chunk_size is not None:
                model.set_chunk_size(chunk_size)
                logger.info("chunk_size set to %d", chunk_size)
            builder = make_builder(api, ccd_cache or (model_path if Path(model_path).is_dir() else None))
        output = result = payload = features = chain_infos = lm_hidden_states = None
        failed = False
        try:
            payload = load_embed_cache(cache_path, model.device)
            features = payload["features"]
            chain_infos = payload["chain_infos"]
            lm_hidden_states = payload["lm_hidden_states"]

            if seed is not None:
                import numpy as np

                random.seed(seed)
                np.random.seed(seed % 2**32)
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)

            with torch.no_grad():
                with _lm_dropout_ctx(pkg, model, lm_dropout):
                    output = model(
                        **features,
                        lm_hidden_states=lm_hidden_states,
                        num_loops=num_loops,
                        num_sampling_steps=num_sampling_steps,
                        num_diffusion_samples=num_diffusion_samples,
                    )

            result = builder.decode(
                output,
                features,
                chain_infos,
                num_diffusion_samples=num_diffusion_samples,
                complex_id=name,
            )
            if isinstance(result, list):
                result = result[0]

            with TemporaryDirectory(dir=output_dir) as temp:
                staged = write_result_layout(Path(temp), name, result)
                if not all((staged / p.name).stat().st_size for p in required):
                    raise ValueError(f"Incomplete fold output for {name}")
                target.mkdir(exist_ok=True)
                # An interruption between file moves must not look like a legacy cache hit.
                record_cache(marker, key, [])
                for pattern in (config.BOLTZ_PLDDT_PATTERN, config.BOLTZ_CONFIDENCE_PATTERN):
                    filename = pattern.format(name=name)
                    if not (staged / filename).exists():
                        (target / filename).unlink(missing_ok=True)
                files = [p.replace(target / p.name) for p in staged.iterdir()]
                record_cache(marker, key, files)
            done += 1
            logger.info("folded %s", name)
        except Exception as exc:
            failed = True
            logger.error("FAILED %s: %s", name, exc)
        finally:
            del output, result, payload, features, chain_infos, lm_hidden_states
        if failed and torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info("Stage 2 complete: %d/%d complexes folded", done, len(jobs))
    return int(done != len(jobs))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="ESMFold2 stage 2: fold trunk from cached embeddings into ipSAE layout"
    )
    parser.add_argument(
        "-i", "--embed-dir", required=True, help="Stage-1 embedding cache directory"
    )
    parser.add_argument(
        "-o", "--output", required=True,
        help="Output root (per-complex Boltz/ipSAE dirs)",
    )
    parser.add_argument("-m", "--model", required=True, help="ESMFold2 trunk checkpoint dir or HF id")
    parser.add_argument(
        "--ccd", default=None, help="Dir containing ccd.pkl (default: the --model dir)"
    )
    parser.add_argument("--device", default=config.ESMFOLD2_DEVICE)
    parser.add_argument("--num-loops", type=int, default=config.ESMFOLD2_LOOPS)
    parser.add_argument("--num-sampling-steps", type=int, default=config.ESMFOLD2_SAMPLING_STEPS)
    parser.add_argument("--num-diffusion-samples", type=int, default=config.ESMFOLD2_DIFFUSION_SAMPLES)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--lm-dropout", type=float, default=config.ESMFOLD2_LM_DROPOUT)
    parser.add_argument(
        "--chunk-size", type=int, default=None,
        help="Chunk transformer FFNs over sequence length to cap memory on large complexes",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--weights-dir", type=Path, help=config.WEIGHTS_HELP)
    args = parser.parse_args()
    weights = config.weights_dir(args.weights_dir)
    os.environ.update(config.hub_environment(weights))
    args.model, _, args.ccd = config.esm_sources(weights, args.model, ccd=args.ccd)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    return run_fold(
        embed_dir=Path(args.embed_dir),
        output_dir=Path(args.output),
        model_path=args.model,
        ccd_cache=args.ccd,
        device=args.device,
        num_loops=args.num_loops,
        num_sampling_steps=args.num_sampling_steps,
        num_diffusion_samples=args.num_diffusion_samples,
        seed=args.seed,
        lm_dropout=args.lm_dropout,
        chunk_size=args.chunk_size,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    raise SystemExit(main())
