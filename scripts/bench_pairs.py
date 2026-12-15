"""Score only the ordered pairs listed in a labelled table, without using labels for inference."""

import csv
import json
import logging
import math
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from tempfile import mkdtemp

if __package__:
    from . import config, simplefold2_screen as sf
    from .bench_batch import run_predictions
    from .calc_ipsae import SCORE_COLUMNS, ipsae_path, score_prediction, score_sample
    from .case_pipeline import prepare_cases, prepare_msa, run_cases
    from .gpu_schedule import device_groups
    from .infer_cuda import check_sharded_backends
    from .pair_batch import Pair, crop_pair, export_pair, record_plan
    from .prediction_io import structure_positions
    from .run_report import Prediction, predictions, write_table
    from .utils import file_sha256, protein_records, protein_sequence, write_json
    from .workflow import managed_path, nonnegative_float, pair_identity, result_directory
else:
    import config
    import simplefold2_screen as sf
    from bench_batch import run_predictions
    from calc_ipsae import SCORE_COLUMNS, ipsae_path, score_prediction, score_sample
    from case_pipeline import prepare_cases, prepare_msa, run_cases
    from gpu_schedule import device_groups
    from infer_cuda import check_sharded_backends
    from pair_batch import Pair, crop_pair, export_pair, record_plan
    from prediction_io import structure_positions
    from run_report import Prediction, predictions, write_table
    from utils import file_sha256, protein_records, protein_sequence, write_json
    from workflow import managed_path, nonnegative_float, pair_identity, result_directory


SIMPLEFOLD = "simplefold2"
TABLE_SUFFIXES = (".tsv", ".csv", ".txt")
COLUMNS = ("protein1", "protein2", "label")
COMMON = ("iptm", "ptm", "mean_plddt", *SCORE_COLUMNS.values())
RANKING = ("ranking_score", "has_clash", "fraction_disordered")
APPLE = ("gpde", "complex_iplddt", "complex_ipde")
TASK_FIELDS = ("pair", "model", "seed", "status", "stage", "inference", "prediction", "log", "reason",
               "pae_cutoff", "dist_cutoff", *COMMON, *RANKING, *APPLE)
ERRORS = (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.CalledProcessError)


def model_name(value):
    key = value.lower()
    return SIMPLEFOLD if key in ("simplefoldv2", "simplefold-v2", "sf2") else key


def add_arguments(parser):
    group = parser.add_argument_group("带标签的蛋白对表格")
    group.add_argument("--fasta", "--fasta-dir", type=Path, help="用 FASTA 文件或目录将前两列的蛋白 ID 映射到序列")
    msa = group.add_mutually_exclusive_group()
    msa.add_argument("--msa", dest="use_msa", action="store_true", default=None, help="获取并使用 MSA，允许联网补齐")
    msa.add_argument("--no-msa", dest="use_msa", action="store_false", help="只将序列传给模型")
    group.add_argument("--crop", "--trim-disorder", dest="trim_disorder", action="store_true",
                       help="用已有 MSA 或 --msa 检索到的比对运行 DISOPRED3 末端裁剪")
    group.add_argument("--disopred-dir", type=Path, help="DISOPRED 安装目录")
    group.add_argument("--pae-cutoff", type=nonnegative_float, default=config.SCORE_PAE_CUTOFF)
    group.add_argument("--dist-cutoff", type=nonnegative_float, default=config.SCORE_DISTANCE_CUTOFF)
    sf.add_predictor_arguments(parser.add_argument_group("SimpleFold2"))


def read_pairs(path, fasta=None):
    """Retain the original three fields and assign identities by ordered, normalized sequences."""
    records = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        delimiter = None
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            if delimiter is None:
                delimiter = "\t" if "\t" in line else "," if "," in line else " "
            try:
                fields = next(csv.reader([line.strip(" \r\n")], delimiter=delimiter, skipinitialspace=True, strict=True))
            except csv.Error as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            fields = tuple(value.strip() for value in fields)
            if not records and tuple(v.lower() for v in fields) == COLUMNS:
                continue
            if len(fields) != 3 or not all(fields[:2]):
                raise ValueError(f"{path}:{number}: expected protein1, protein2 and label")
            if fields[2] not in ("0", "1"):
                raise ValueError(f"{path}:{number}: label must be 0 or 1")
            records.append((number, fields))
    if not records:
        raise ValueError(f"No labelled pairs in {path}")

    lookup = {}
    if fasta is not None:
        fasta = fasta.expanduser()
        files = [fasta] if not fasta.is_dir() else sorted(
            f for f in fasta.iterdir() if f.is_file() and f.suffix.lower() in (".fa", ".faa", ".fasta"))
        wanted = {key for _, fields in records for key in fields[:2]}
        for file in files:
            entries = protein_records(file)
            if fasta.is_dir() and len(entries) == 1:
                entries.append((file.stem, entries[0][1]))
            for key, seq in entries:
                if key in wanted and lookup.setdefault(key, seq) != seq:
                    raise ValueError(f"Conflicting FASTA sequences for {key!r}")
    unique, rows = {}, []
    for number, fields in records:
        if fasta is not None:
            try:
                sequences = tuple(lookup[key] for key in fields[:2])
            except KeyError as exc:
                raise ValueError(f"{path}:{number}: missing FASTA ID {exc}") from exc
        else:
            sequences = tuple(protein_sequence(v, f"{path}:{number}: {column} (use --fasta for IDs)")
                              for column, v in zip(COLUMNS[:2], fields[:2]))
        name = unique.setdefault(sequences, Path(f"pair_{len(unique) + 1:09d}"))
        rows.append((name, dict(zip(COLUMNS, fields))))
    return rows, {name: seqs for seqs, name in unique.items()}


def fail(entries, stage, reason):
    for row in entries:
        if row["status"] in ("pending", "predicted"):
            row.update(status="failed", stage=stage, reason=str(reason))
            if stage == "msa":
                row["log"] = "msa.log"
            elif stage == "trim":
                row["log"] = f"pairs/{row['pair']}/trim.log"


def scored(row, summary, scores):
    if not scores or not all(math.isfinite(scores[key]) for key in SCORE_COLUMNS.values()):
        raise ValueError("Missing or invalid interface scores")
    values = {}
    for key in ("iptm", "ptm", "mean_plddt", *RANKING, *APPLE):
        value = summary.get(key, summary.get("avg_plddt") if key == "mean_plddt" else None)
        if value is None:
            continue
        if key == "has_clash" and isinstance(value, bool):
            value = int(value)
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"Invalid {key}")
        if key in ("iptm", "ptm", "has_clash", "fraction_disordered") and not 0 <= value <= 1:
            raise ValueError(f"Out-of-range {key}")
        if key == "mean_plddt" and not 0 <= value <= 100:
            raise ValueError("Out-of-range mean pLDDT")
        values[key] = value
    row.update(values)
    row.update(status="ok", stage="score", **scores)


def metrics(model):
    if model == SIMPLEFOLD:
        return COMMON + RANKING + APPLE
    return COMMON + RANKING if config.MODELS[model].binary == "cf-af3" else COMMON


def write_reports(root, output, records, tasks, models):
    write_table(managed_path(root, "bench_rows.tsv"), ("row", "pair"),
                (dict(row=i, pair=path.name) for i, (path, _) in enumerate(records, 1)))
    write_table(managed_path(root, "bench_tasks.tsv"), TASK_FIELDS,
                (row for entries in tasks.values() for row in entries))
    columns = {model: metrics(model) for model in models}
    fields = [*COLUMNS, *(f"{model}_{metric}" for model in models for metric in columns[model])]
    results = {}
    for path, entries in tasks.items():
        results[path] = {}
        for model in models:
            group = [row for row in entries if row["model"] == model]
            if any(row["status"] != "ok" for row in group):
                continue
            for metric in columns[model]:
                if all(metric in row for row in group):
                    value = median(row[metric] for row in group)
                    results[path][f"{model}_{metric}"] = format(value, ".12g")
    write_table(output, fields, ({**fields_in, **results[path]} for path, fields_in in records))


def simplefold_files(folder, directory, name, seed):
    structure, _ = sf.read_score(directory, name, seed)
    prefix = f"{name}_seed_{seed}"
    pae = structure.with_name(prefix + "_pae.npz")
    summary = structure.with_name(prefix + "_confidences.json")
    artifacts = {p.name: file_sha256(managed_path(folder, p)) for p in (structure, pae, summary)}
    return structure, pae, summary, artifacts


def run_simplefold(root, refs, tasks, args, interpreter, scorer_digest):
    """Batch identical missing seed sets. A verified seed can be rescored without another model call."""
    folder = managed_path(root, SIMPLEFOLD)
    folder.mkdir(exist_ok=True)
    settings = sf.predictor_settings(args, interpreter)
    missing = defaultdict(dict)
    work = []
    digests = {}
    for path, ref in refs.items():
        pending = [row for row in tasks[path] if row["model"] == SIMPLEFOLD and row["status"] == "pending"]
        if not pending:
            continue
        for a3m in ref.a3ms:
            if a3m not in digests:
                digests[a3m] = file_sha256(a3m)
        request = dict(settings=settings, inputs=pair_identity(ref.sequences), a3ms=[digests[p] for p in ref.a3ms])
        seeds = []
        for row in pending:
            row["stage"] = "infer"
            marker = managed_path(folder, f"{path.name}_seed_{row['seed']}.json")
            cached = None
            if marker.exists():
                try:
                    previous = json.loads(marker.read_text(encoding="utf-8"))
                    if previous["request"] == request:
                        directory = managed_path(folder, previous["directory"])
                        files = simplefold_files(folder, directory, path.name, row["seed"])
                        if previous["artifacts"] != files[-1]:
                            raise ValueError("SimpleFold2 checksum mismatch")
                        cached = (directory, files)
                except (OSError, KeyError, TypeError, ValueError) as exc:
                    logging.warning("Recomputing %s after a cache validation failure (%s)", marker.name, exc)
            if cached is None:
                seeds.append(row["seed"])
            work.append((path, row, marker, request, cached))
        if seeds:
            missing[tuple(seeds)][path.name] = tuple(zip(Pair.chains, ref.sequences))

    locations = {}
    for seeds, pairs in missing.items():
        attempt = Path(mkdtemp(prefix="batch-", dir=folder))
        alignments = {name: refs[Path(name)].a3ms for name in pairs}
        try:
            generated, codes = sf.predict_missing(attempt, pairs, alignments, interpreter, args, seeds=seeds,
                                                   msa_mode="provided" if args.use_msa else "single", write_pae=True)
            locations.update(generated)
            if any(codes):
                logging.warning("SimpleFold2 exited with %s, checking individual outputs in %s", codes, attempt)
        except ERRORS as exc:
            for name in pairs:
                fail([r for r in tasks[Path(name)] if r["model"] == SIMPLEFOLD and r["seed"] in seeds], "infer", exc)

    def score(item):
        path, row, marker, request, cached = item
        if row["status"] != "pending":
            return
        try:
            directory = cached[0] if cached else locations[path.name]
            row["log"] = str((directory / "predict.log").relative_to(root))
            files = cached[1] if cached else simplefold_files(folder, directory, path.name, row["seed"])
            structure, pae, summary, artifacts = files
            prefix = f"{path.name}_seed_{row['seed']}"
            if not cached:
                structure_positions(structure, refs[path].sequences)
            row.update(stage="score", inference="reused" if cached else "computed",
                       prediction=str(structure.relative_to(root)))
            details = managed_path(root, refs[path].case_dir / config.RESULT_DIRS["score"] / prefix)
            _, scores = score_prediction(pae, structure, args.pae_cutoff, args.dist_cutoff, details, scorer_digest)
            scored(row, json.loads(summary.read_text()), scores)
            if not cached:
                try:
                    write_json(marker, dict(request=request, directory=str(directory.relative_to(folder)), artifacts=artifacts))
                except OSError as exc:
                    logging.warning("Cannot save SimpleFold2 cache record %s (%s)", marker, exc)
        except ERRORS as exc:
            fail([row], row["stage"], exc)

    with ThreadPoolExecutor(args.score_workers) as workers:
        list(workers.map(score, work))


def execute(root, output, records, pairs, native, jobs, models, interpreter, args):
    record_plan(root, [("query", q) for q, _ in pairs.values()], [("target", t) for _, t in pairs.values()],
                dict(mode="labelled", msa=args.use_msa, trim=args.trim_disorder))
    refs = {path: Pair(seqs, Path("pairs") / path, pair_identity(seqs), a3ms=[]) for path, seqs in pairs.items()}
    tasks = {path: [dict(pair=path.name, model=job.model, seed=job.seed, status="pending", stage="msa", log="",
                         pae_cutoff=args.pae_cutoff, dist_cutoff=args.dist_cutoff) for job in jobs] for path in refs}
    scorer_digest = file_sha256(ipsae_path)
    prepare = prepare_msa if args.use_msa or args.trim_disorder else None
    native_rows = {path: rows[:len(native)] for path, rows in tasks.items()}

    def transform(path, alignments):
        ref = refs[path]
        try:
            if args.trim_disorder:
                export_pair(root, ref.case_dir, zip(Pair.chains, ref.sequences))
                crop_pair(root, ref, args)
                if not args.use_msa:
                    ref.a3ms = []
            else:
                ref.a3ms = [alignments[seq] for seq in ref.sequences]
        except ERRORS as exc:
            fail(tasks[path], "trim", exc)
            return False
        return True

    def failed(entries, stage, reason):
        if stage == "msa":
            entries = tasks[Path(entries[0]["pair"])]
        fail(entries, stage, reason)

    def score(path, cancelled):
        details = managed_path(root, refs[path].case_dir / config.RESULT_DIRS["score"])
        for row in native_rows[path]:
            if cancelled.is_set() or row["status"] != "predicted":
                continue
            try:
                row["stage"] = "score"
                summary, scores, error = score_sample(managed_path(root, row["prediction"]).parent, args.pae_cutoff,
                                                      args.dist_cutoff, details, scorer_digest)
                if error:
                    raise ValueError(error)
                scored(row, summary, scores)
            except ERRORS as exc:
                fail([row], "score", exc)

    interrupted = False
    try:
        if native:
            run_cases(root, refs, native_rows, native, args, score, failed, prepare=prepare,
                      predict_cases=run_predictions, transform=transform)
        else:
            prepare_cases(root, refs, tasks, args, fail, prepare, transform, {}, lambda paths: None)
        if interpreter:
            run_simplefold(root, refs, tasks, args, interpreter, scorer_digest)
    except (KeyboardInterrupt, *ERRORS) as exc:
        interrupted = isinstance(exc, KeyboardInterrupt)
        logging.error("%s", str(exc) or "Interrupted")
        for entries in tasks.values():
            for row in entries:
                fail([row], row["stage"], str(exc) or "Interrupted")
    finally:
        write_reports(root, output, records, tasks, models)
    failed_count = sum(row["status"] != "ok" for entries in tasks.values() for row in entries)
    logging.info("%d rows, %d unique pairs, %d failed tasks. Results: %s", len(records), len(pairs), failed_count, output)
    if failed_count:
        logging.error("See %s for failed tasks", root / "bench_tasks.tsv")
    return 130 if interrupted else int(bool(failed_count))


def benchmark(args, parser):
    if args.chains or args.dockq_bin:
        parser.error("--chains and --dockq-bin require PDB/mmCIF references")
    if args.disopred_dir and not args.trim_disorder:
        parser.error("--disopred-dir requires --crop")
    if args.use_msa is False and args.msa_server:
        parser.error("--no-msa conflicts with --msa-server")
    allow_search = bool(args.use_msa or args.msa_server)
    if args.use_msa is None:
        args.use_msa = bool(args.msa_dir or args.msa_server or args.msa_offline)
    args.msa_offline = args.msa_offline or not allow_search
    models = list(dict.fromkeys(args.model or [config.BENCH_DEFAULT_MODEL]))
    if "all" in models:
        models = [*config.MODELS, SIMPLEFOLD]
    native_models = [m for m in models if m != SIMPLEFOLD]
    if args.gpu_profile and not native_models:
        parser.error("--gpu-profile requires at least one native model")
    native = list(predictions(native_models, args.seed))
    jobs = native.copy()
    interpreter = None
    if SIMPLEFOLD in models:
        interpreter = sf.predictor_python(args, parser)
        jobs.extend(Prediction(f"{SIMPLEFOLD}_seed-{s}", SIMPLEFOLD, s) for s in dict.fromkeys(args.seed or [42]))
    args.device_groups = device_groups(args, native_models)
    if args.gpus_per_fold > 1:
        check_sharded_backends(native_models, args.cuda_dir)
    source = args.input.expanduser().resolve()
    records, pairs = read_pairs(source, args.fasta)
    destination = args.result_dir.expanduser().absolute()
    if destination.suffix.lower() == ".tsv" and not destination.is_dir():
        output = destination
        directory = destination.with_suffix(".work")
    else:
        directory = destination
        output = directory / config.BENCH_RESULTS_FILENAME
    protected = {output.resolve(), *(directory.resolve() / name for name in ("bench_tasks.tsv", "bench_rows.tsv"))}
    if source in protected or output.is_symlink() or (args.fasta and args.fasta.expanduser().resolve() in protected):
        parser.error("Use a separate output TSV, distinct from the input")
    with result_directory(directory) as root:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True,
                            handlers=[logging.FileHandler(managed_path(root, "bench.log"), encoding="utf-8"),
                                      logging.StreamHandler()])
        return execute(root, output, records, pairs, native, jobs, models, interpreter, args)
