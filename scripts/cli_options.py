"""Shared CLI arguments and the run → infer contract. No model imports here."""

import argparse
import math
import os
from copy import copy
from pathlib import Path

if __package__:
    from . import config
    from .gpu_schedule import add_gpu_arguments
else:
    import config
    from gpu_schedule import add_gpu_arguments


# Keep examples beside the parser contract. These are also parsed in the CLI tests.
EXAMPLES = {
    "run": ("-i pairs.tsv --model af2m -o results/pair",
            "-i pairs.tsv --model af2m boltz-2 --dry-run"),
    "screen": ("-i pairs.tsv -o results/screen",
               "-i pairs.tsv --top-k 10 --refine-model af2m -o results/refine",
               "--contacts -i pairs.tsv -o results/contacts"),
    "bench": ("pairs -i pairs.tsv -o scores.tsv", "structure -i refs/ -o results/bench",
              "screen -i results/screen --labels labels.tsv"),
    "bench pairs": ("-i pairs.tsv -o scores.tsv", "-i pairs.tsv --mode concat -o contacts.tsv"),
    "bench structure": ("-i refs/ -o results/bench", "-i complex.cif --chains A B --model boltz-2 -o results/ab"),
    "bench screen": ("-i results/screen --labels labels.tsv", "-i results/screen --baseline results/direct -o metrics.json"),
    "msa": ("-i pairs.tsv -o alignments", "-i proteins.fa --msa-server local colabfold -o shared",
            "-i proteins.fa --msa-dir alignments --msa-offline -o local",
            "add --msa-dir msa1 msa2 --msa-out merged"),
    "msa add": ("--msa-dir msa1 msa2 --msa-out merged", "--msa-dir msa1,msa2 --msa-dir msa3 -o merged"),
    "trim": ("-i pairs.tsv --msa-dir alignments -o cropped",),
    "infer": ("-i pairs.tsv --model af2m --msa-dir alignments -o predictions",
              "-i pairs.tsv --model ef2-fast -o predictions-fast"),
    "score": ("--result-dir results/pair", "-i predictions -o scores.csv"),
    "export": ("-i pairs.tsv --msa-dir alignments -o inputs.json",
               "--pairs pairs.tsv --msa-dir alignments --format boltz -o inputs/"),
    "models": ("", "install --model af2 af2m"),
    "models install": ("--model af2 af2m", "--model sf2 --sf-version 155m --weights-dir weights"),
    "doctor": ("--quick", "--model af2m", "create --model af2m"),
    "doctor create": ("--model af2m", "--skip-weights"),
    "update": ("",),
}


class CommandHelp(argparse.RawDescriptionHelpFormatter):
    """Show one short and one long spelling. Legacy aliases remain accepted."""

    def _format_action_invocation(self, action):
        if len(action.option_strings) > 1:
            action = copy(action)
            short = [flag for flag in action.option_strings if len(flag) == 2]
            long = [flag for flag in action.option_strings if flag.startswith("--")]
            action.option_strings = short[:1] + long[:1] or action.option_strings[:1]
        return super()._format_action_invocation(action)


def example(command, index=0, *, program="structppi"):
    return f"{program} {command} {EXAMPLES[command][index]}".rstrip()


def examples(command):
    return "示例\n" + "\n".join(f"  {example(command, i)}" for i in range(len(EXAMPLES[command])))


def command_parser(command, description, *, epilog=None, usage=None):
    footer = examples(command)
    if epilog:
        footer = f"{epilog}\n\n{footer}"
    return argparse.ArgumentParser(prog=f"structppi {command}", description=description, usage=usage,
                                   formatter_class=CommandHelp, epilog=footer)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def nonnegative_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite, nonnegative number")
    return number


def seed_value(value: str) -> int:
    seed = int(value)
    if not 0 <= seed < 2**32:
        raise argparse.ArgumentTypeError("seed must be between 0 and 4294967295")
    return seed


def add_pair_inputs(parser):
    parser.add_argument("-i", "--input", "--pairs", type=Path, required=True, metavar="PAIRS.tsv",
                        help="逐行读取配对表，前两列为蛋白质序列，第三列可选 0/1 标签")


def add_result_dir(parser, *, required=True, help_text="结果目录，重复运行时复用已完成的预测"):
    parser.add_argument(
        "-o",
        "--output",
        "--result-dir",
        dest="result_dir",
        type=Path,
        required=required,
        metavar="DIR",
        help=help_text,
    )


def add_models(parser, *, required=False, default=None):
    hint = f"。默认值为 {default}" if default else ""
    parser.add_argument(
        "--model",
        type=config.model_name,
        choices=(*config.MODELS, "all"),
        metavar="MODEL",
        action="extend",
        nargs="+",
        required=required,
        help=f"可指定多个模型，all 表示全部{hint}。用 structppi models 查看名称和简写",
    )


def add_sf2_version(parser):
    def version(value):
        name = config.sf2_checkpoint(value)
        if name not in config.SF2_VARIANTS.values():
            raise argparse.ArgumentTypeError(f"Choose one of {', '.join(config.SF2_VARIANTS)}")
        return name

    versions = parser.add_mutually_exclusive_group()
    versions.add_argument(
        "--sf-version",
        dest="sf_model",
        type=version,
        default="3b",
        metavar="VERSION",
        help=f"SimpleFold2 默认 3b，可选 {', '.join(config.SF2_VARIANTS)}",
    )
    versions.add_argument("--sf-model", dest="sf_model", type=config.sf2_checkpoint, help=argparse.SUPPRESS)


def add_seeds(parser):
    parser.add_argument(
        "--seed",
        action="extend",
        nargs="+",
        type=seed_value,
        metavar="N",
        help="一个或多个随机种子，省略时使用各模型的默认值",
    )


def add_execution(parser, *, batch=True):
    group = parser.add_argument_group("推理与资源")
    add_gpu_arguments(group)
    if batch:
        group.add_argument(
            "--batch-size",
            type=positive_int,
            default=config.BENCH_BATCH_SIZE,
            metavar="N",
            help="多卡调度每次分配或独立后端每批处理的复合物上限，默认 %(default)s，常驻推理逐个处理",
        )
    group.add_argument(
        "--seed-batch-size",
        type=positive_int,
        default=config.SEED_BATCH_SIZE,
        metavar="N",
        help="同一复合物每次最多提交的种子数，默认 %(default)s，设为 1 可逐个提交",
    )
    group.add_argument("--weights-dir", type=Path, metavar="DIR", help=config.WEIGHTS_HELP)
    group = parser.add_argument_group("SimpleFold2")
    add_sf2_version(group)
    group.add_argument("--sf-steps", type=positive_int, metavar="N",
                       help="SimpleFold2 扩散采样步数，默认使用模型配置（标准版 200）。减少步数会改变预测结果")
    group.add_argument(
        "--sf-workers",
        "--screen-workers",
        dest="screen_workers",
        type=positive_int,
        metavar="N",
        help="SimpleFold2 并发副本数上限",
    )
    _add_compatibility_options(parser)


def _add_compatibility_options(parser):
    """Keep old scripts and developer comparisons working without requiring backend choices."""

    def option(name, **kwargs):
        parser.add_argument(name, help=argparse.SUPPRESS, **kwargs)

    option("--cuda-dir", type=Path)
    option("--device", default="cuda")
    option("--simplefold2-python", default=os.environ.get("SIMPLEFOLD2_PYTHON"))
    option("--sampler", choices=("auto", "reference", "cuda-graph", "native"), default="auto")
    option("--offload-plm", action="store_true")
    option("--cache-dir", type=Path)
    option("--backend", choices=("cuda", "python"))
    option("--esm-python")
    option("--esm-model", default=os.environ.get("ESMFOLD2_MODEL"))
    option("--esmc", default=os.environ.get("ESMC_MODEL"))
    option("--ccd")
    option("--esm-cache-dir", type=Path)
    option("--embed-seed", type=seed_value, default=0)
    option("--esmc-precision", choices=("bf16", "fp32", "fp8"), default=config.ESMFOLD2_PRECISION)
    option("--max-msa-sequences", type=positive_int, default=config.ESMFOLD2_MAX_MSA_SEQUENCES)
    option("--num-loops", type=positive_int, default=config.ESMFOLD2_LOOPS)
    option("--num-sampling-steps", type=positive_int, default=config.ESMFOLD2_SAMPLING_STEPS)
    option("--lm-dropout", type=nonnegative_float, default=config.ESMFOLD2_LM_DROPOUT)
    option("--chunk-size", type=positive_int)


def add_msa_search_options(group, *, standalone=False):
    group.add_argument("--msa-dir", type=Path, metavar="DIR", help="优先复用本地 A3M，默认向比对服务请求缺失项")
    group.add_argument("--msa-offline", action="store_true", help="只使用本地比对，不向服务器提交序列")
    group.add_argument("--msa-server", metavar="SERVER", nargs="+", action="extend",
                       help="可选 local、colabfold 或服务 URL。local colabfold 并发分配不同序列，部分序列会发往公网。"
                            "省略时优先读取 MMSEQS_SERVICE_HOST_URL 和 msa.toml")
    group.add_argument(
        *(("-n", "--cpu") if standalone else ("--msa-cpu",)),
        type=positive_int,
        default=config.MSA_WORKERS if standalone else None,
        metavar="N",
        help=f"比对总并发上限，默认 {config.MSA_WORKERS}，公共 ColabFold 最多占用 1 个名额",
    )
    group.add_argument(
        "--timeout" if standalone else "--msa-timeout",
        type=positive_int,
        default=config.MSA_TIMEOUT,
        metavar="SEC",
        help="每条序列在每个服务上的超时秒数，默认 %(default)s",
    )


def add_msa_options(parser, *, cached_only=False):
    group = parser.add_argument_group("序列比对")
    mode = group.add_mutually_exclusive_group()
    # MSA is automatic. Keep the explicit positive form for existing workflows.
    mode.add_argument("--msa", dest="no_msa", action="store_false", default=None, help=argparse.SUPPRESS)
    mode.add_argument("--no-msa", action="store_true", help="仅用序列推理。ESMFold2 Fast 系列自动使用此模式")
    if cached_only:
        group.add_argument("--msa-dir", "-a3m", type=Path, metavar="DIR", help="读取已有 A3M，infer 不发起搜索")
    else:
        add_msa_search_options(group)


def add_crop_options(parser, *, batch=False):
    concurrency = "。批量裁剪按可用 CPU 自动并发，显式指定 --msa-cpu 可覆盖" if batch else ""
    parser.add_argument(
        "--crop",
        "--trim-disorder",
        dest="trim_disorder",
        action="store_true",
        help="根据 MSA 裁剪无序末端，首次使用时自动准备 DISOPRED3 和 PSI-BLAST" + concurrency,
    )


def msa_stage_options(args):
    """Forward the same search and cache policy for one pair or a ready queue."""
    options = ["--cpu", str(args.msa_cpu), "--timeout", str(args.msa_timeout)]
    if args.msa_server:
        servers = [args.msa_server] if isinstance(args.msa_server, str) else args.msa_server
        options.extend(["--msa-server", *servers])
    if getattr(args, "msa_offline", False):
        options.append("--msa-offline")
    if args.msa_dir:
        options.extend(["--msa-dir", str(args.msa_dir.expanduser().resolve())])
    return options


def score_stage_options(args, *, workers=None):
    return ["--pae-cutoff", str(args.pae_cutoff), "--dist-cutoff", str(args.dist_cutoff),
            "--score-workers", str(args.score_workers if workers is None else workers)]


def add_scoring(parser, *, cutoffs=True):
    group = parser.add_argument_group("评分")
    group.add_argument(
        "--score-workers",
        type=positive_int,
        default=config.SCORE_WORKERS,
        metavar="N",
        help="并发评分任务上限，默认 %(default)s",
    )
    if cutoffs:
        group.add_argument(
            "--pae-cutoff",
            type=nonnegative_float,
            default=config.SCORE_PAE_CUTOFF,
            metavar="N",
            help="ipSAE 的 PAE 阈值，默认 %(default)s",
        )
        group.add_argument(
            "--dist-cutoff",
            type=nonnegative_float,
            default=config.SCORE_DISTANCE_CUTOFF,
            metavar="N",
            help="ipSAE 的距离阈值（Å），默认 %(default)s",
        )


def parse_prediction_args(parser, argv):
    return validate_prediction_args(parser, parser.parse_args(argv))


def configure_contacts(parser, args, option):
    """Both screen and labelled pairs use the same contact-only models and queue."""
    models = (args.model,) if isinstance(args.model, str) else (args.model or ())
    if any(model not in (*config.CONTACT_MODELS, "all") for model in models):
        parser.error(f"{option} supports --model ptxm or ef2.1-fast")
    if args.gpus_per_fold != 1:
        parser.error(f"{option} uses one GPU per pair. Use --devices for independent jobs.")
    if args.backend == "python":
        parser.error(f"{option} requires the CUDA backend")
    args.contacts = True
    args.model = config.CONTACT_MODELS if not models or "all" in models else config.selected_models(models)
    args.backend = "cuda"
    if args.no_msa is None and not (args.msa_dir or args.msa_offline or args.msa_server):
        args.no_msa = True


def validate_prediction_args(parser, args):
    if hasattr(args, "msa_cpu"):
        # Only an explicit --msa-cpu overrides local crop parallelism. Keep
        # the default for remote requests independent of the machine size.
        args.crop_workers = args.msa_cpu
        args.msa_cpu = args.msa_cpu or config.MSA_WORKERS
    models = [args.model] if isinstance(args.model, str) else (args.model or [])
    selected = config.selected_models([*models, *(getattr(args, "refine_model", None) or [])])
    # A crop can need a search even if all prediction checkpoints are sequence-only.
    uses_msa = any(config.MODELS[name].supports_msa for name in selected or (config.BENCH_DEFAULT_MODEL,))
    if args.no_msa and getattr(args, "msa_server", None):
        parser.error("--no-msa conflicts with --msa-server")
    if not uses_msa and not getattr(args, "trim_disorder", False):
        if args.no_msa is False:
            parser.error("ESMFold2 Fast models use sequence only. Remove --msa or select a standard model.")
        args.no_msa = True
    elif args.no_msa is None:
        args.no_msa = False
    if args.no_msa:
        # A separately requested crop can still use an existing alignment.
        args.msa_offline = True
    if args.sf_steps is not None:
        if config.SIMPLEFOLD2 not in selected:
            parser.error("--sf-steps requires SimpleFold2")
        if args.sf_steps > 4096:
            parser.error("--sf-steps must be between 1 and 4096")
        if args.sf_steps == 200 and args.sf_model in config.SF2_VARIANTS.values():
            # An explicit stock schedule has the same identity as the default.
            args.sf_steps = None
    esm_models = config.ESMFOLD2_MODELS.intersection(selected)
    if args.backend is None:
        args.backend = os.getenv("STRUCTPPI_ESM_BACKEND", "cuda") if esm_models else "cuda"
    if args.backend == "python":
        if not esm_models:
            parser.error("--backend python requires --model esmfold2 or --refine-model esmfold2")
        if args.esm_model and len(esm_models) > 1:
            parser.error("--esm-model or ESMFOLD2_MODEL can override only one ESMFold2 variant at a time")
        if args.esm_model:
            for name in config.ESMFOLD2_MODELS:
                if args.esm_model == config.MODELS[name].python_model and name not in esm_models:
                    parser.error(f"--esm-model {args.esm_model} requires --model {name}")
        if args.devices is not None and args.device not in ("cuda", "cuda:0"):
            parser.error("--devices runs each ESMFold2 replica on its local cuda:0")
        if args.lm_dropout > 1:
            parser.error("--lm-dropout must be between 0 and 1")
    return args


def inference_options(args) -> list[str]:
    """Forward only the options used by the single-pair infer subprocess."""
    models = config.selected_models(args.model)
    options = ["--model", *models, "--seed-batch-size", str(args.seed_batch_size)]
    if args.seed is not None:
        options.extend(["--seed", *map(str, args.seed)])
    if args.no_msa:
        options.append("--no-msa")
    if args.trim_disorder:
        options.append("--crop")
    if args.devices is not None:
        options.extend(["--devices", args.devices, "--gpus-per-fold", str(args.gpus_per_fold)])
    if args.device != "cuda":
        options.extend(["--device", args.device])
    for flag, path in (
        ("--gpu-profile", args.gpu_profile),
        ("--cuda-dir", args.cuda_dir),
        ("--weights-dir", args.weights_dir),
    ):
        if path is not None:
            options.extend([flag, str(path.expanduser().resolve())])
    if config.SIMPLEFOLD2 in models:
        options.extend(["--sf-model", args.sf_model])
        if args.sf_steps is not None:
            options.extend(["--sf-steps", str(args.sf_steps)])
        if args.sampler != "auto":
            options.extend(["--sampler", args.sampler])
        if args.simplefold2_python:
            options.extend(["--simplefold2-python", args.simplefold2_python])
        if args.offload_plm:
            options.append("--offload-plm")
        if args.cache_dir:
            options.extend(["--cache-dir", str(args.cache_dir.expanduser().resolve())])
        if args.screen_workers:
            options.extend(["--sf-workers", str(args.screen_workers)])
    if not config.ESMFOLD2_MODELS.isdisjoint(models) and (args.backend == "python" or os.getenv("STRUCTPPI_ESM_BACKEND")):
        options.extend(["--backend", args.backend])
    if args.backend == "python":
        for key in (
            "esm_python",
            "esm_model",
            "esmc",
            "ccd",
            "esm_cache_dir",
            "embed_seed",
            "esmc_precision",
            "max_msa_sequences",
            "num_loops",
            "num_sampling_steps",
            "lm_dropout",
            "chunk_size",
        ):
            value = getattr(args, key)
            if value is not None:
                options.extend(["--" + key.replace("_", "-"), str(value)])
    return options
