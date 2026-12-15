"""Shared CLI arguments and the run → infer contract. No model imports here."""

import argparse
import math
import os
from pathlib import Path

if __package__:
    from . import config
    from .gpu_schedule import add_gpu_arguments
else:
    import config
    from gpu_schedule import add_gpu_arguments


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


def add_pair_inputs(parser, *, single=False):
    source = "单条蛋白质序列" if single else "一条或多条蛋白质序列"
    parser.add_argument("-q", "--query", type=Path, required=True, metavar="FASTA", help=f"查询链，{source}")
    parser.add_argument("-t", "--target", type=Path, required=True, metavar="FASTA", help=f"目标链，{source}")


def add_result_dir(parser, *, required=True):
    parser.add_argument(
        "-o",
        "--output",
        "--result-dir",
        dest="result_dir",
        type=Path,
        required=required,
        metavar="DIR",
        help="结果目录，重复运行时复用已完成的预测",
    )


def add_models(parser, *, required=False, default=None):
    hint = f"。默认使用 {default}" if default else ""
    parser.add_argument(
        "--model",
        type=config.model_name,
        choices=(*config.MODELS, "all"),
        metavar="MODEL",
        action="extend",
        nargs="+",
        required=required,
        help=f"可选 {', '.join(config.MODELS)}。可指定多个模型，all 表示全部{hint}",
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
            help="每批最多处理的复合物数，默认 %(default)s",
        )
    group.add_argument(
        "--seed-batch-size",
        type=positive_int,
        default=config.SEED_BATCH_SIZE,
        metavar="N",
        help="每批最多处理的种子数，默认 %(default)s，设为 1 可关闭合并",
    )
    group.add_argument("--weights-dir", type=Path, metavar="DIR", help="模型权重目录")
    add_sf2_version(group)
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
    option("--esm-model", default=os.environ.get("ESMFOLD2_MODEL", config.ESMFOLD2_PYTHON_MODEL))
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


def add_msa_options(parser, *, benchmark=False):
    group = parser.add_argument_group("序列比对")
    if benchmark:
        mode = group.add_mutually_exclusive_group()
        mode.add_argument(
            "--msa",
            dest="use_msa",
            action="store_true",
            default=None,
            help="使用 MSA，允许联网补齐。参考结构模式默认开启，表格模式默认关闭",
        )
        mode.add_argument("--no-msa", dest="use_msa", action="store_false", help="只将序列传给模型")
    else:
        group.add_argument("--no-msa", action="store_true", help="只将序列传给模型")
    group.add_argument("--msa-dir", type=Path, metavar="DIR", help="按序列复用本地 A3M 缓存")
    group.add_argument("--msa-offline", action="store_true", help="只使用本地比对，不向服务器提交序列")
    group.add_argument("--msa-server", metavar="URL", help="仅使用指定的 ColabFold 兼容服务")
    group.add_argument(
        "--msa-cpu",
        type=positive_int,
        default=config.MSA_WORKERS,
        metavar="N",
        help="并发比对任务数，默认 %(default)s",
    )
    group.add_argument(
        "--msa-timeout",
        type=positive_int,
        default=config.MSA_TIMEOUT,
        metavar="SEC",
        help="每条序列在每个服务上的超时秒数，默认 %(default)s",
    )


def add_crop_options(parser):
    parser.add_argument(
        "--crop",
        "--trim-disorder",
        dest="trim_disorder",
        action="store_true",
        help="根据 MSA 用 DISOPRED3 裁剪无序末端",
    )
    parser.add_argument("--disopred-dir", type=Path, metavar="DIR", help="DISOPRED 安装目录")


def add_scoring(parser, *, cutoffs=True):
    group = parser.add_argument_group("评分")
    group.add_argument(
        "--score-workers",
        type=positive_int,
        default=config.SCORE_WORKERS,
        metavar="N",
        help="并发评分进程数，默认 %(default)s",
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
    args = parser.parse_args(argv)
    models = [args.model] if isinstance(args.model, str) else (args.model or [])
    selected = config.selected_models([*models, *(getattr(args, "refine_model", None) or [])])
    if args.backend is None:
        args.backend = os.getenv("STRUCTPPI_ESM_BACKEND", "cuda") if "esmfold2" in selected else "cuda"
    if args.backend == "python":
        if "esmfold2" not in selected:
            parser.error("--backend python requires --model esmfold2 or --refine-model esmfold2")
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
    if "esmfold2" in models and (args.backend == "python" or os.getenv("STRUCTPPI_ESM_BACKEND")):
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
