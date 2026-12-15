"""Process a bounded group of queries per GPU weight transfer.

The three phases follow Apple's Predictor.run_query and sample_query from
ml-simplefold 68e4228 (copyright Apple Inc., see native/LICENSE.apple).
The original run loop still owns publication order and per-query failures.
"""

import copy
import json
import time

# Allow roughly 2 GiB of PLM states per group. Larger individual inputs run
# alone. Each residue retains 81*2560 FP32 values and 31*1280 BF16 per seed.
MAX_STATES = 2 * 1024**3


def groups(queries, seed_count):
    group, total = [], 0
    for query in queries:
        length = sum(len(chain.sequence) * len(chain.chain_ids) for chain in query.chains)
        cost = length * (81 * 2560 * 4 + 31 * 1280 * 2 * seed_count)
        if group and (total + cost > MAX_STATES or len(group) == 16):
            yield group
            group, total = [], 0
        group.append(query)
        total += cost
    if group:
        yield group


def staged_queries(worker, queries, output, seeds, msa_mode, force):
    """Only one network is active at a time. Keep other candidates on the CPU."""
    for group in groups(queries, len(seeds)):
        if len(group) == 1:
            yield group[0]
            continue
        pending = {q.name: stages(worker, q, output / q.name, seeds, msa_mode, force) for q in group}
        failures = {}
        for _ in ("encoders", "structure"):
            for name, task in list(pending.items()):
                try:
                    next(task)
                except Exception as exc:
                    # Let Apple's run loop handle this query without losing its siblings.
                    failures[name] = exc.with_traceback(None)
                    del pending[name]
        for query in group:
            worker.staged = failures.pop(query.name, None) or pending.pop(query.name)
            try:
                yield query
            finally:
                worker.staged = None


def stages(worker, query, directory, seeds, msa_mode, force):
    """Suspend after embedding and sampling, then finish scoring and writing in order."""
    import numpy as np
    import torch
    from simplefold2 import predict

    start = time.perf_counter()
    predict.validate(query)
    built = predict.build_structure(query)
    data = predict.featurize({"atom_array": built["atom_array"], "extra_info": built["extra_info"]})
    base = predict.model_inputs(data)
    directory.mkdir(parents=True, exist_ok=True)
    msas, sources = predict.resolve_msas(
        query, msa_mode, directory, force=force, msa_cache_dir=directory.parent / "msas"
    )
    tokens = int(base["restype"].shape[0])
    atoms = int(base["ref_pos"].shape[0])
    worker._check_lengths(query, base)
    worker._check_memory(query, tokens)
    timings = {"featurize_s": round(time.perf_counter() - start, 2)}
    worker._place("plm", tokens)
    t = time.perf_counter()
    esmc = worker._plm(worker.esmc, base).cpu()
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
    e1 = {s: worker._plm(worker.e1, {**base, **inputs[s]}).cpu() for s in seeds}
    timings["e1_s"] = round(time.perf_counter() - t, 2)
    elapsed = time.perf_counter() - start
    yield

    start = time.perf_counter()
    worker._place("trunk", tokens)
    coords = {}
    timings["sample_s"] = {}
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
