"""Score only the ordered pairs listed in a labelled table, without using labels for inference."""

import json
import logging
import math
from pathlib import Path
from statistics import median

if __package__:
    from . import cli_options as cli, config, contact_maps, environment
    from .bench_batch import benchmark_directory, run_predictions
    from .calc_ipsae import SCORE_COLUMNS, ipsae_path, score_sample
    from .case_pipeline import prepare_msa, run_cases
    from .pair_batch import Pair, crop_pair, export_pair, record_plan
    from .run_report import write_table
    from .pair_inputs import COLUMNS, chain_index, screen_pair_name, sequence_pairs
    from .utils import file_sha256
    from .workflow import managed_path, pair_identity
else:
    import cli_options as cli
    import config
    import contact_maps
    import environment
    from bench_batch import benchmark_directory, run_predictions
    from calc_ipsae import SCORE_COLUMNS, ipsae_path, score_sample
    from case_pipeline import prepare_msa, run_cases
    from pair_batch import Pair, crop_pair, export_pair, record_plan
    from run_report import write_table
    from pair_inputs import COLUMNS, chain_index, screen_pair_name, sequence_pairs
    from utils import file_sha256
    from workflow import managed_path, pair_identity


TABLE_SUFFIXES = (".tsv", ".csv", ".txt")
COMMON = ("iptm", "ptm", "mean_plddt", *SCORE_COLUMNS.values())
EXTRA = tuple(dict.fromkeys(field for spec in config.MODELS.values() for field in spec.score_fields))
TASK_INFO = ("pair", "model", "seed", "checkpoint", "status", "stage", "inference", "prediction", "log", "reason")
TASK_FIELDS = (*TASK_INFO, "pae_cutoff", "dist_cutoff", *COMMON, *EXTRA)
ERRORS = (OSError, ValueError, TypeError, KeyError, RuntimeError)


def add_arguments(parser):
    group = parser.add_argument_group("带标签的蛋白对表格")
    group.add_argument("--mode", choices=("struct", "concat"), default="struct",
                       help="struct 预测结构并计算界面指标（默认）。concat 仅计算链间接触图，score 为最大残基接触概率")
    group.add_argument("--fasta", "--fasta-dir", type=Path, help="用 FASTA 文件或目录将前两列的蛋白 ID 映射到序列")
    group.add_argument("--reuse-from", type=Path, metavar="DIR", action="append", default=[],
                       help="复用其他 bench pairs 的匹配预测。concat 也可复用 screen --contacts。可重复指定")
    cli.add_crop_options(group)


def read_pairs(path, fasta=None):
    """Retain the original three fields and assign identities by ordered, normalized sequences."""
    unique, rows = {}, []
    for fields, sequences in sequence_pairs(path, fasta):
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
    for key in ("iptm", "ptm", "mean_plddt", *EXTRA):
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


def score_prediction(root, ref, row, scorer_digest):
    prediction = managed_path(root, row["prediction"])
    if "score" in row:
        # Fresh and imported maps already passed validation. A local cache hit only checked its digest.
        if row["score"] is None:
            row["score"] = contact_maps.max_contact_probability(prediction, ref.sequences)
        row.update(status="ok", stage="score")
        return
    details = managed_path(root, ref.case_dir / config.RESULT_DIRS["score"])
    summary, scores, error = score_sample(prediction.parent, row["pae_cutoff"], row["dist_cutoff"],
                                          details, scorer_digest)
    if error:
        raise ValueError(error)
    scored(row, summary, scores)


def write_reports(root, output, records, tasks, models, *, contacts=False):
    write_table(managed_path(root, "bench_rows.tsv"), ("row", "pair"),
                (dict(row=i, pair=path.name) for i, (path, _) in enumerate(records, 1)))
    task_fields = (*TASK_INFO, "score") if contacts else TASK_FIELDS
    write_table(managed_path(root, "bench_tasks.tsv"), task_fields,
                (row for entries in tasks.values() for row in entries))
    columns = {model: ("score",) if contacts else COMMON + config.MODELS[model].score_fields for model in models}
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
                    results[path][f"{model}_{metric}"] = value if contacts else format(value, ".12g")
    write_table(output, fields, ({**fields_in, **results[path]} for path, fields_in in records))


def screen_lookup(source, plan):
    """Resolve only requested pairs without materialising the full screen product."""
    queries, targets = (chain_index(plan[role])[1] for role in ("queries", "targets"))
    count = len(plan["targets"])

    def lookup(key):
        q, t = key
        if q in queries and t in targets:
            return source / "contacts" / screen_pair_name(queries[q], targets[t], count)
        return None

    return lookup


def reuse_lookup(source, directory, *, contacts):
    """Pair numbers are local to a plan. Look up candidates by ordered sequence digests."""
    source = source.expanduser().resolve()
    if source.suffix.lower() == ".tsv" and not source.is_dir():
        report = source.name == config.BENCH_RESULTS_FILENAME or (contacts and source.name == "screen.tsv")
        if report and (source.parent / "pair_plan.json").is_file():
            source = source.parent
        else:
            source = source.with_suffix(".work").resolve()
    destination = directory.resolve()
    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("--reuse-from and output must be separate directories")
    plan_path = managed_path(source, "pair_plan.json")
    if not plan_path.is_file():
        raise ValueError(f"--reuse-from requires a bench pairs result directory: {source}")
    try:
        plan = json.loads(plan_path.read_bytes())
        if plan["schema"] != 1:
            raise ValueError("unsupported pair plan schema")
        if contacts and plan["settings"]["mode"] == "contacts":
            return screen_lookup(source, plan)
        if plan["settings"]["mode"] != "labelled":
            raise ValueError("not a labelled pair plan")
        pairs = zip(plan["queries"], plan["targets"], strict=True)
        index = {}
        for i, ((q, query), (t, target)) in enumerate(pairs, 1):
            if (q, t) != Pair.chains or not all(isinstance(s, str) and len(s) == 64 for s in (query, target)):
                raise ValueError("invalid pair identity")
            index[query, target] = source / "pairs" / f"pair_{i:09d}"
        return index.get
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid --reuse-from plan {plan_path}: {exc}") from exc


def execute(root, output, records, pairs, jobs, models, args, sources):
    settings = dict(mode="labelled", msa=not args.no_msa, trim=args.trim_disorder)
    if args.contacts:
        settings["output_format"] = "contacts"
    if args.sf_steps is not None:
        settings["sf_steps"] = args.sf_steps
    record_plan(root, [("query", q) for q, _ in pairs.values()], [("target", t) for _, t in pairs.values()],
                settings)
    if args.contacts:
        args.cuda_dir = environment.contact_backend(args.cuda_dir, models)
    refs = {}
    for path, seqs in pairs.items():
        inputs = pair_identity(seqs)
        key = inputs["query"], inputs["target"]
        candidates = tuple(case for lookup in sources if (case := lookup(key)) is not None)
        refs[path] = Pair(seqs, Path("pairs") / path, inputs, reuse_dirs=candidates)
    score_fields = dict(score=None) if args.contacts else dict(pae_cutoff=args.pae_cutoff, dist_cutoff=args.dist_cutoff)
    tasks = {path: [dict(pair=path.name, model=job.model, seed=job.seed, checkpoint=config.checkpoint_name(job.model, args),
                         status="pending", stage="msa", log="", **score_fields) for job in jobs] for path in refs}
    scorer_digest = None if args.contacts else file_sha256(ipsae_path)
    prepare = prepare_msa if not args.no_msa or args.trim_disorder else None

    def crop(path, alignments):
        ref = refs[path]
        try:
            export_pair(root, ref.case_dir, zip(Pair.chains, ref.sequences))
            crop_pair(root, ref)
        except ERRORS as exc:
            fail(tasks[path], "trim", exc)
            return False
        return True

    def score(path, cancelled):
        for row in tasks[path]:
            if cancelled.is_set() or row["status"] != "predicted":
                continue
            try:
                score_prediction(root, refs[path], row, scorer_digest)
            except ERRORS as exc:
                fail([row], "score", exc)

    interrupted = False
    try:
        run_cases(root, refs, tasks, jobs, args, score, fail, prepare=prepare,
                  predict_cases=run_predictions, transform=crop if args.trim_disorder else None)
    except (KeyboardInterrupt, *ERRORS) as exc:
        interrupted = isinstance(exc, KeyboardInterrupt)
        logging.error("%s", str(exc) or "Interrupted")
        for entries in tasks.values():
            for row in entries:
                fail([row], row["stage"], str(exc) or "Interrupted")
    finally:
        write_reports(root, output, records, tasks, models, contacts=args.contacts)
    failed_count = sum(row["status"] != "ok" for entries in tasks.values() for row in entries)
    logging.info("%d rows, %d unique pairs, %d failed tasks. Results: %s", len(records), len(pairs), failed_count, output)
    if failed_count:
        logging.error("See %s for failed tasks", root / "bench_tasks.tsv")
    return 130 if interrupted else int(bool(failed_count))


def benchmark(args, parser, models, jobs):
    if args.chains or args.dockq_bin:
        parser.error("--chains and --dockq-bin require PDB/mmCIF references")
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
    sources = [reuse_lookup(path, directory, contacts=args.contacts) for path in args.reuse_from]
    with benchmark_directory(directory) as root:
        return execute(root, output, records, pairs, jobs, models, args, sources)
