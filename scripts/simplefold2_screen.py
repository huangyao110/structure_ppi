"""Fast ipTM-only ranking using one SimpleFold2 predictor per GPU replica."""

import heapq
import json
import time
from contextlib import closing, nullcontext

if __package__:
    from . import config
    from . import simplefold2_runner as sf
    from .gpu_schedule import dispatch
    from .prediction_io import structure_positions
    from .progress import InferenceProgress, console
    from .utils import file_sha256, write_json
    from .workflow import managed_path
else:
    import config
    import simplefold2_runner as sf
    from gpu_schedule import dispatch
    from prediction_io import structure_positions
    from progress import InferenceProgress, console
    from utils import file_sha256, write_json
    from workflow import managed_path


def verified_score(root, directory, name, pair, seed):
    folder = managed_path(root, directory / name)
    structure, score = sf.read_score(directory, name, seed)
    confidence = structure.with_name(f"{name}_seed_{seed}_confidences.json")
    digests = {p.name: file_sha256(managed_path(root, p)) for p in (structure, confidence)}
    marker = managed_path(folder, ".verified.json")
    if marker.exists():
        if json.loads(marker.read_text()) != digests:
            raise ValueError("SimpleFold2 output checksum mismatch")
    else:
        structure_positions(structure, tuple(seq for _, seq in pair))
        write_json(marker, digests)
    return dict(pair=name, query=pair[0][0], target=pair[1][0], status="scored", iptm=score,
                structure=structure.relative_to(root))


def recover_scores(root, output, pairs, seed, progress):
    # Also recover completed candidates if the coordinator died before writing screen.tsv.
    recovered = {}
    for path in sorted(output.rglob("pair_*/seed_*/*_confidences.json")):
        name = path.parent.parent.name
        if name not in pairs:
            continue
        try:
            recovered[name] = verified_score(root, path.parents[2], name, pairs[name], seed)
            progress.finish(name, reused=True)
        except (OSError, ValueError):
            continue
    return recovered


def predict_missing(output, pairs, alignments, interpreter, args, *, seeds, msa_mode, progress):
    devices = (None,) if args.devices is None else tuple((d,) for group in args.device_groups for d in group)
    count = min(len(devices), len(pairs), args.screen_workers or len(devices))
    checkpoints = [args.sf_model, None]
    if count > 1:
        checkpoints = sf.prepare_checkpoints(interpreter, args, output)
        if args.offload_plm:
            count = min(count, sf.offload_replica_limit(checkpoints))
            console(f"Using {count} SimpleFold2 replica(s) with PLM offload")
    costs = {name: sum(len(seq) for _, seq in pair) ** 2 for name, pair in pairs.items()}
    shards = [{} for _ in range(count)]
    if count == 1:
        shards[0] = pairs
    else:
        loads = [(0, i) for i in range(count)]
        for name in sorted(pairs, key=costs.get, reverse=True):
            work, i = loads[0]
            shards[i][name] = pairs[name]
            heapq.heapreplace(loads, (work + costs[name], i))
    folders = [output] if count == 1 else [output / f"shard_{i + 1:03d}" for i in range(count)]
    if count > 1:
        for folder in folders:
            folder.mkdir()
    locations = {name: folder for folder, shard in zip(folders, shards) for name in shard}

    def run(item, group, cancelled):
        folder, shard = item
        # Shard placement is cost-balanced. Submit each replica's queries shortest first.
        records = {name: (tuple(seq for _, seq in shard[name]), alignments[name])
                   for name in sorted(shard, key=costs.get)}
        log = folder / "predict.log"
        console(f"SimpleFold2 predicting {len(shard)} pairs. Progress log: {log}")
        # Keep Apple's single shard manifest and progress stream. The native
        # predictor consumes the shard one complex at a time in its own process.
        resident = args.sampler == "native" and not args.simplefold2_python
        session = closing(sf.BatchWorker(config.sf2_cache(args))) if resident else nullcontext()
        with log.open("w", encoding="utf-8") as stream, session as worker:
            if group:
                print(f"CUDA_VISIBLE_DEVICES={','.join(group)}", file=stream)
            try:
                return sf.predict(folder, records, interpreter, args, checkpoints, group, cancelled,
                                  seeds=seeds, msa_mode=msa_mode, write_pae=False, log=stream,
                                  on_query=progress.finish if progress.active else None, worker=worker)
            except (OSError, RuntimeError) as exc:
                print(f"Cannot start predictor: {exc}", file=stream)
                return 1

    codes = list(dispatch(devices[:count], zip(folders, shards), run))

    return locations, codes


def rank(root, pairs, alignments, interpreter, args):
    with InferenceProgress(len(pairs), "Screen") as progress:
        return _rank(root, pairs, alignments, interpreter, args, progress)


def _rank(root, pairs, alignments, interpreter, args, progress):
    output = managed_path(root, "simplefold2")
    resume = output.exists()
    output.mkdir(exist_ok=True)
    completed = recover_scores(root, output, pairs, args.seed, progress) if resume else {}
    missing = {k: v for k, v in pairs.items() if k not in completed}
    codes, failed = [], []

    if missing:
        progress.start("simplefold2")
        attempt = output
        if resume:
            attempt = output / f"retry_{time.time_ns()}"
            attempt.mkdir()
        paths = {name: [] if args.no_msa else [alignments[seq] for _, seq in pair]
                 for name, pair in missing.items()}
        locations, codes = predict_missing(attempt, missing, paths, interpreter, args, seeds=[args.seed],
                                           msa_mode="single" if args.no_msa else "provided",
                                           progress=progress)
    for name, (query, target) in missing.items():
        row = {"pair": name, "query": query[0], "target": target[0]}
        try:
            completed[name] = verified_score(root, locations[name], name, pairs[name], args.seed)
        except (OSError, ValueError) as exc:
            failed.append({**row, "status": "failed", "reason": str(exc)})
        progress.finish(name, failed=name not in completed)
    return list(completed.values()), failed, set(missing), not any(codes)


def main(argv=None):
    """Compatibility entry point for scripts/simplefold2_screen.py."""
    if __package__:
        from .screen import main as screen_main
    else:
        from screen import main as screen_main
    return screen_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
