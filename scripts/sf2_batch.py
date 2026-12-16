"""Stage single-complex requests and bounded groups for standalone predictors.

The three phases follow Apple's Predictor.run_query and sample_query from
ml-simplefold 68e4228 (copyright Apple Inc., see native/LICENSE.apple).
The original run loop still owns publication order and per-query failures.
"""

import copy
import json
import time
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

# Allow roughly 2 GiB of PLM states per group. Larger individual inputs run
# alone. Each residue retains 81*2560 FP32 values and 31*1280 BF16 per seed.
MAX_STATES = 2 * 1024**3


def available_host_bytes():
    """Memory available to this process, including any enclosing cgroup limits."""
    available = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) * 1024
    # The job can have a smaller cgroup-v2 allocation than the host.
    for record in Path("/proc/self/cgroup").read_text().splitlines():
        if record.startswith("0::"):
            mount = Path("/sys/fs/cgroup")
            group = mount / record[3:].lstrip("/")
            while group.is_relative_to(mount):
                limit = group / "memory.max"
                usage = group / "memory.current"
                if limit.is_file() and usage.is_file():
                    value = limit.read_text().strip()
                    if value != "max":
                        available = min(available, int(value) - int(usage.read_text()))
                group = group.parent
    return available


def featurize(predict, built):
    """Share read-only conversions of the same reference within one CPU query."""
    from atomworks.ml.transforms import chirals
    from simplefold2.data import transforms

    data = {"atom_array": built["atom_array"], "extra_info": built["extra_info"]}
    convert = getattr(transforms, "atom_array_from_rdkit", None)
    if convert is None or getattr(chirals, "atom_array_from_rdkit", None) is not convert:
        return predict.featurize(data)
    # These two consumers in the pinned runtime only read the arrays. The
    # isolated worker processes one query at a time on the CPU. Its transfer
    # thread only moves weights. Never share molecule references between jobs.
    cached = lru_cache(maxsize=128)(convert)
    transforms.atom_array_from_rdkit = chirals.atom_array_from_rdkit = cached
    try:
        return predict.featurize(data)
    finally:
        transforms.atom_array_from_rdkit = chirals.atom_array_from_rdkit = convert
        cached.cache_clear()


def query_length(query):
    return sum(len(chain.sequence) * len(chain.chain_ids) for chain in query.chains)


def groups(queries, seed_count):
    group, total = [], 0
    for query in queries:
        length = query_length(query)
        cost = length * (81 * 2560 * 4 + 31 * 1280 * 2 * seed_count)
        if group and (total + cost > MAX_STATES or len(group) == 16):
            yield group
            group, total = [], 0
        group.append(query)
        total += cost
    if group:
        yield group


def staged_queries(worker, queries, output, seeds, msa_mode, force):
    """A resident predictor finishes one complex before starting the next."""
    import torch

    if getattr(worker, "resident_worker", False):
        batches = ([query] for query in queries)
    else:
        batches = groups(queries, len(seeds))
    for group in batches:
        single = len(group) == 1
        if single and (len(seeds) != 1 or not worker.can_overlap(query_length(group[0]))):
            yield group[0]
            continue
        pending = {
            q.name: stages(worker, q, output / q.name, seeds, msa_mode, force, single) for q in group
        }
        failures = {}
        for _ in ("encoders", "structure"):
            for name, task in list(pending.items()):
                try:
                    next(task)
                except Exception as exc:
                    # Let Apple's run loop handle this query without losing its siblings.
                    failures[name] = exc.with_traceback(None)
                    del pending[name]
        if single and isinstance(failures.get(group[0].name), torch.cuda.OutOfMemoryError):
            # A concurrent allocation can invalidate the initial estimate. No
            # prediction has been written yet. Retry once with the same seed
            # through the upstream loop, keeping only one module on the GPU.
            worker.overlap_disabled = True
            worker._release(set())
            torch.cuda.empty_cache()
            yield group[0]
            continue
        for query in group:
            worker.staged = failures.pop(query.name, None) or pending.pop(query.name)
            try:
                yield query
            finally:
                worker.staged = None


def stages(worker, query, directory, seeds, msa_mode, force, overlap=False):
    """Suspend after embedding and sampling, then finish scoring and writing in order."""
    import numpy as np
    import torch
    from simplefold2 import predict

    start = time.perf_counter()
    predict.validate(query)
    length = query_length(query)
    with worker.prefetch("plm", length) if overlap else nullcontext():
        built = predict.build_structure(query)
        data = featurize(predict, built)
        base = predict.model_inputs(data)
        directory.mkdir(parents=True, exist_ok=True)
        msas, sources = predict.resolve_msas(
            query, msa_mode, directory, force=force, msa_cache_dir=directory.parent / "msas"
        )
        tokens = int(base["restype"].shape[0])
        atoms = int(base["ref_pos"].shape[0])
        feature_time = time.perf_counter() - start
    worker._check_lengths(query, base)
    worker._check_memory(query, tokens)
    timings = {"featurize_s": round(feature_time, 2)}
    worker._place("plm", tokens)
    t = time.perf_counter()
    # Only one live candidate and one seed may retain the two encoders’ states.
    overlap = overlap and worker.can_overlap(tokens)
    state_device = worker.device if overlap else "cpu"
    esmc = worker._plm(worker.esmc, base).to(state_device)
    timings["esmc_s"] = round(time.perf_counter() - t, 2)
    inputs = {
        s: predict.sample_msa_inputs(
            base,
            msas,
            np.random.default_rng(s),
            n_msa=worker.n_msa,
            max_msa_seqlen=worker.max_msa_seqlen,
            max_context_tokens=worker.max_context_tokens,
            tokenizer=worker.tokenizer,
        )
        for s in seeds
    }
    del msas
    t = time.perf_counter()
    e1 = {s: worker._plm(worker.e1, {**base, **inputs[s]}).to(state_device) for s in seeds}
    timings["e1_s"] = round(time.perf_counter() - t, 2)
    elapsed = time.perf_counter() - start
    yield

    start = time.perf_counter()
    worker._place("trunk", tokens)
    coords = {}
    timings["sample_s"] = {}
    with worker.prefetch("confidence", tokens) if overlap else nullcontext():
        for seed in seeds:
            cached = {worker.esmc_idx: esmc.to(worker.device), worker.e1_idx: e1[seed].to(worker.device)}
            features = {k: v.clone() if torch.is_tensor(v) else copy.copy(v) for k, v in base.items()}
            features.update(inputs[seed])
            rng = torch.Generator(device=worker.device).manual_seed(int(seed))
            t = time.perf_counter()
            coords[seed] = worker.model.sample(features, generator=rng, cached_plm=cached).float().cpu().numpy()
            timings["sample_s"][str(seed)] = round(time.perf_counter() - t, 2)
            del cached, features
    elapsed += time.perf_counter() - start
    yield

    start = time.perf_counter()
    keep = dict(esmc=esmc, e1=e1, msa_inputs=inputs)
    confidence = worker.score_query(query, data, base, seeds, coords, keep, timings)
    paths = {}
    for seed in seeds:
        name = f"{query.name}_seed_{seed}"
        prefix = directory / f"seed_{seed}" / name
        prefix.parent.mkdir(parents=True, exist_ok=True)
        path = prefix.with_name(name + "_sample_0.cif")
        conf = confidence.get(seed)
        predict.write_structure(
            data["atom_array"],
            coords[seed],
            str(path),
            entry_id=name,
            b_factors=None if conf is None else conf["plddt"],
        )
        if conf is not None:
            worker._write_confidence(prefix, conf)
        paths[seed] = str(path)
    ranking = predict._write_ranking(directory, confidence, paths) if confidence else None
    timings["total_s"] = round(elapsed + time.perf_counter() - start, 2)
    info = dict(seeds=seeds, tokens=tokens, atoms=atoms, warnings=query.warnings)
    if ranking is not None:
        info["ranking"] = ranking
    resolved = dict(
        info,
        queries={query.name: query.to_json()},
        smiles_ligands={},
        msa=dict(mode=msa_mode, n_msa=worker.n_msa, chains=sources),
    )
    (directory / "inference_query.json").write_text(json.dumps(resolved, indent=2) + "\n", encoding="utf-8")
    yield dict(info, structures=list(paths.values()), timings=timings)
