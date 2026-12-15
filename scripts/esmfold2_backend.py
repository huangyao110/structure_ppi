"""Python worker for a batch of ESMFold2 complexes and fold seeds."""

import fcntl
import gc
import json
import logging
import os
import random
import sys
from contextlib import ExitStack
from pathlib import Path

if __package__:
    from . import config
    from .esmfold2_common import ComplexSpec, request_key
    from .esmfold2_embed import run_embed
    from .esmfold2_fold import run_fold
else:
    import config
    from esmfold2_common import ComplexSpec, request_key
    from esmfold2_embed import run_embed
    from esmfold2_fold import run_fold


def predict(request, work):
    # Confine deterministic reduction settings to this worker, never to other models.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import torch

    torch.use_deterministic_algorithms(True, warn_only=True)
    cache = Path(request["cache"]) if request["cache"] else work / "embeddings"
    cache.mkdir(parents=True, exist_ok=True)
    settings = request["embedding"]
    torch.manual_seed(settings["seed"])
    np.random.seed(settings["seed"])
    random.seed(settings["seed"])
    specs, jobs = {}, []
    for item in request["queries"]:
        key = request_key(settings=settings, sequences=item["sequences"], alignments=item["digests"])
        paths = [Path(p) for p in item["alignments"]] or [None] * len(item["sequences"])
        chains = list(zip(item["sequences"], paths, strict=True))
        (a, msa_a), (b, msa_b), *others = chains
        specs[key] = ComplexSpec(key, "A", "B", a, b, msa_a, msa_b, tuple(others))
        for seed in item["seeds"]:
            jobs.append((cache / (key + config.EMBED_CACHE_SUFFIX), f"{item['name']}_{seed}", seed))

    ready = set()
    shared = dict(model_path=settings["model"], device=request["device"], ccd_cache=settings["ccd"], overwrite=False)
    with ExitStack() as locks:
        # A split seed batch can have multiple devices requesting the same embedding.
        if request["cache"]:
            for key in sorted(specs):
                lock = locks.enter_context((cache / f"{key}.lock").open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX)
        failed = run_embed(None, None, cache, a3m_dir=None, use_msa=False, specs=specs.values(), completed=ready,
                           esmc_path=settings["esmc"], seed=settings["seed"], esmc_precision=settings["precision"],
                           max_msa_sequences=settings["max_msa"], **shared)
    # Release possible cyclic references to the language model before placing the trunk.
    gc.collect()
    # Model initialization must be independent of whether embeddings were cached.
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    valid = [job for job in jobs if job[0].stem in ready]
    if not valid:
        return 1
    code = run_fold(cache, work, jobs=valid, seed=None, num_diffusion_samples=1,
                    num_loops=request["loops"], num_sampling_steps=request["steps"],
                    chunk_size=request["chunk_size"], lm_dropout=request["lm_dropout"], **shared)
    return code or failed


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    manifest = Path(sys.argv[1])
    raise SystemExit(predict(json.loads(manifest.read_text()), manifest.parent))
