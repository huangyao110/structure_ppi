"""Public workflow commands and compatibility routes for earlier CLIs."""

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

if __package__:
    from .scripts import cli_options as cli, config, environment
else:
    from scripts import cli_options as cli, config, environment

CLI_NAME = "structppi" if __package__ else "python main.py"

# Only these workflows appear in the public command list.
SUBCOMMANDS = {
    "run": ("workflow", "从序列到结构预测和界面评分，支持单对和批量运行"),
    "screen": ("screen", "提取链间接触图，或按 ipTM 初筛并复筛"),
    "bench": ("bench", "pairs 表格评分、structure 结构基准、screen 离线筛选评估"),
    "msa": ("msa", "生成或复用序列比对，msa add 可合并多个比对目录"),
    "trim": ("trim_disorder", "按已有比对裁剪单对或整张配对表，批量导出 TSV 和 MSA 目录"),
    "infer": ("infer_cuda", "用指定模型进行结构预测"),
    "score": ("calc_ipsae", "对项目结果或外部预测目录计算界面评分"),
    "export": ("export", "按指定配对或全组合导出 ProteinX 或 Boltz 输入"),
    "models": ("models", "列出模型、版本、简写、MSA 支持及权重目录，models install 安装权重"),
    "doctor": ("environment", "验证运行环境和模型，doctor create 可创建受管环境"),
    "update": ("environment", "从 GitHub 更新当前安装"),
}

# Keep existing scripts usable without advertising duplicate entry points.
ALIASES = {
    "ipsae": ("score",),
    "evaluate-screen": ("bench", "screen"),
    "to-proteinx": ("export", "--format", "proteinx"),
    "to-infer": ("export",),
    "to-infer-pairs": ("export", "--format", "boltz"),
    **{name: ("doctor", "create") for name in ("create", *config.CREATE_ALIASES)},
}
LEGACY_STAGES = {
    "esmfold2-embed": ("esmfold2_embed", "-i pairs.tsv -m weights/esmfold2 -o embeddings --no-msa"),
    "esmfold2-fold": ("esmfold2_fold", "-i embeddings -m weights/esmfold2 -o predictions"),
}


def build_help_parser() -> argparse.ArgumentParser:
    common = (("run", 0), ("screen", 1), ("bench pairs", 0), ("bench screen", 0))
    examples = "\n".join(f"  {cli.example(command, index, program=CLI_NAME)}" for command, index in common)
    parser = argparse.ArgumentParser(
        prog=CLI_NAME, description="StructPPI 复合物预测、筛选与评估",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"示例\n{examples}\n\n查看参数请运行 {CLI_NAME} <子命令> --help",
    )
    parser.add_argument("--version", action="version", version=f"structppi {config.__version__}", help="显示版本号")
    commands = parser.add_subparsers(metavar="<子命令>")
    for name, (_, description) in SUBCOMMANDS.items():
        commands.add_parser(name, help=description, add_help=False)
    return parser


def run_subcommand(sub_cmd: str, script_args: list[str]) -> int:
    if script_args[:1] == ["--"]:
        script_args = script_args[1:]
    if sub_cmd in ALIASES:
        sub_cmd, *prefix = ALIASES[sub_cmd]
        script_args = [*prefix, *script_args]
    if sub_cmd in {"doctor", "update"}:
        return environment.main([sub_cmd, *script_args])
    package = f"{__package__}.scripts" if __package__ else "scripts"
    if sub_cmd == "rename-msa":
        tools = f"{__package__}.tools" if __package__ else "tools"
        return importlib.import_module(f"{tools}.rename_msa").main(script_args)
    # These commands only need the standard library and never activate the prediction runtime.
    help_requested = any(arg in ("-h", "--help") for arg in script_args)
    offline = (help_requested or sub_cmd in {"models", "export"}
               or (sub_cmd == "bench" and script_args[:1] == ["screen"])
               or (sub_cmd == "msa" and script_args[:1] == ["add"]))
    try:
        if not offline:
            environment.apply_runtime(sub_cmd)
    except (OSError, ValueError) as exc:
        print(f"Environment could not be activated: {exc}. Run `{CLI_NAME} doctor`.", file=sys.stderr)
        return 1
    if sub_cmd in LEGACY_STAGES:
        module, example = LEGACY_STAGES[sub_cmd]
        script = Path(__file__).resolve().parent / "scripts" / (module + ".py")
        code = subprocess.call([sys.executable, str(script), *script_args])
        if help_requested and code == 0:
            print(f"\n示例\n  {CLI_NAME} {sub_cmd} {example}")
        return code
    module, _ = SUBCOMMANDS[sub_cmd]
    return importlib.import_module(f"{package}.{module}").main(script_args)


def main() -> int:
    argv = sys.argv[1:]
    if not argv:
        build_help_parser().print_help(sys.stderr)
        return 2
    if argv[0] in ("-h", "--help", "--version"):
        build_help_parser().parse_args(argv)
    cmd = argv[0]
    if cmd not in SUBCOMMANDS and cmd not in ALIASES and cmd not in LEGACY_STAGES and cmd != "rename-msa":
        build_help_parser().print_help(sys.stderr)
        print(f"\n未知子命令: {cmd}", file=sys.stderr)
        return 2
    return run_subcommand(cmd, argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
