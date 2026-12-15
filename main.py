import argparse
import importlib
import os
import subprocess
import sys
from pathlib import Path

if __package__:
    from .scripts import config, environment
else:
    from scripts import config, environment

CLI_NAME = "structppi" if __package__ else "python main.py"

SUBCOMMANDS = {
    "update": {
        "script": "scripts/environment.py",
        "help": "从 GitHub 更新当前 Python 环境中安装的 structppi",
        "example": "structppi update",
    },
    "create": {
        "script": "scripts/environment.py",
        "help": "创建适合本机的运行环境",
        "example": "python main.py create --model af2",
    },
    "doctor": {
        "script": "scripts/environment.py",
        "help": "检查环境、准备模型权重，并运行双链推理和评分样例",
        "example": "structppi doctor --model af2",
    },
    "run": {
        "script": "scripts/workflow.py",
        "help": "在同一个结果目录依次运行 MSA、推理和评分",
        "example": "python main.py run -q query.fa -t target.fa --model af2 -o results/",
    },
    "screen": {
        "script": "scripts/simplefold2_screen.py",
        "help": "用 SimpleFold2 初筛双链候选，可提交入围配对至 AF-like 模型",
        "example": "python main.py screen -q queries.fa -t targets.fa -o results/screen --top-k 10 --af-model af2",
    },
    "evaluate-screen": {
        "script": "scripts/screen_evaluation.py",
        "help": "离线评估初筛名额、标注召回率和全量 AF 对照结果",
        "example": "structppi evaluate-screen -i results/screen --baseline results/direct",
    },
    "bench": {
        "script": "scripts/bench.py",
        "help": "给带标签的蛋白对表格追加模型分数，或对参考 PDB/mmCIF 计算 DockQ",
        "example": "python main.py bench -i references/ --model af2 -o results/bench",
    },
    "msa": {
        "script": "scripts/msa.py",
        "help": f"调用远程 MSA 服务，从 FASTA/CSV 生成 {config.A3M_FILENAME}",
        "example": "python main.py msa -i query.fa target.fa --result-dir results/",
    },
    "trim": {
        "script": "scripts/trim_disorder.py",
        "help": "用缓存的 A3M 和 DISOPRED3 预测无序残基，裁剪两条链的末端",
        "example": "python main.py trim -q query.fa -t target.fa --result-dir results/",
    },
    "rename-msa": {
        "script": "scripts/rename_msa_dirs_by_query_md5.py",
        "help": f"按 query 序列 MD5 重命名 MSA 目录，写出 {config.MSA_INDEX_FILENAME}",
        "example": f"python main.py rename-msa msa_out --depth {config.MSA_HASH_DEPTH}",
    },
    "to-proteinx": {
        "script": "scripts/to_proteinx_input.py",
        "help": "query x target 笛卡尔积，生成 ProteinX JSON 输入",
        "example": "python main.py to-proteinx -q query.fa -t target.fa -a3m msa_out -o input.json",
    },
    "to-infer": {
        "script": "scripts/to_infer.py",
        "help": "query x target 笛卡尔积，生成 ProteinX 或 Boltz 推理输入",
        "example": "python main.py to-infer -q query.fa -t target.fa -a3m msa_out -o boltz_in --format boltz",
    },
    "to-infer-pairs": {
        "script": "scripts/to_infer_pairs.py",
        "help": "按 TSV 配对列表，从 FASTA 目录生成 Boltz 推理输入",
        "example": "python main.py to-infer-pairs -f fasta/ -p pairs.tsv -a3m msa_out -o boltz_in",
    },
    "infer": {
        "script": "scripts/infer_cuda.py",
        "help": "用 colabfold-cuda 对一个蛋白质复合物运行结构推理",
        "example": "python main.py infer -q query.fa -t target.fa --model af2 --result-dir results/",
    },
    "ipsae": {
        "script": "scripts/calc_ipsae.py",
        "help": "汇总 ipSAE、pDockQ2、iLIS 和 reactifpTM 等界面评分",
        "example": "python main.py ipsae -i boltz_results/ -o results.csv",
    },
    "score": {
        "script": "scripts/calc_ipsae.py",
        "help": "对结果目录中的推理结构打分",
        "example": "python main.py score --result-dir results/",
    },
    "esmfold2-embed": {
        "script": "scripts/esmfold2_embed.py",
        "help": "ESMFold2 阶段1：跑 ESMC 6B，缓存每个复合物的语言模型嵌入（需 py3.12 esm 环境）",
        "example": "python main.py esmfold2-embed -q query.fa -t target.fa -a3m msa_out -m <ckpt> -o embeds/",
    },
    "esmfold2-fold": {
        "script": "scripts/esmfold2_fold.py",
        "help": "ESMFold2 阶段2：仅加载扩散 trunk，从缓存嵌入折叠并写出 ipSAE 兼容布局",
        "example": "python main.py esmfold2-fold -i embeds/ -m <ckpt> -o esmfold2_out/",
    },
}


def build_epilog() -> str:
    lines = ["子命令详情:"]
    for cmd, info in SUBCOMMANDS.items():
        lines.append(f"  {cmd}")
        lines.append(f"      说明: {info['help']}")
        lines.append(f"      示例: {info['example'].replace('python main.py', CLI_NAME)}")
    lines.append("")
    lines.append(f"查看子命令具体参数: {CLI_NAME} <子命令> --help")
    return "\n".join(lines)


def build_help_parser() -> argparse.ArgumentParser:
    """仅用于生成顶层帮助文本，不参与实际参数解析。"""
    parser = argparse.ArgumentParser(
        prog=CLI_NAME,
        description="structppi_tools 统一脚本入口",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=build_epilog(),
        add_help=False,
    )
    parser.add_argument("--version", action="version", version=f"structppi {config.__version__}", help="显示版本号")
    subparsers = parser.add_subparsers(metavar="<子命令>")
    for cmd, info in SUBCOMMANDS.items():
        subparsers.add_parser(cmd, help=info["help"], add_help=False)
    return parser


def run_subcommand(sub_cmd: str, script_args: list[str]) -> int:
    root = Path(__file__).resolve().parent
    script_path = root / SUBCOMMANDS[sub_cmd]["script"]
    if not script_path.exists():
        raise FileNotFoundError(f"脚本不存在: {script_path}")
    if script_args and script_args[0] == "--":
        script_args = script_args[1:]
    if sub_cmd in {"create", "doctor", "update"}:
        return environment.main([sub_cmd, *script_args])
    screen_with_af = sub_cmd == "screen" and any(a.partition("=")[0] == "--af-model" for a in script_args)
    if sub_cmd == "bench" or screen_with_af:
        os.environ.setdefault("SIMPLEFOLD2_PYTHON", sys.executable)
    if screen_with_af:
        try:
            environment.apply_runtime("run")
        except (OSError, ValueError) as exc:
            print(f"Environment could not be activated: {exc}", file=sys.stderr)
            return 1
    if sub_cmd in {"screen", "evaluate-screen"}:
        package = f"{__package__}.scripts" if __package__ else "scripts"
        return importlib.import_module(f"{package}.{script_path.stem}").main(script_args)
    try:
        environment.apply_runtime(sub_cmd)
    except (OSError, ValueError) as exc:
        print(f"Environment could not be activated: {exc}. Run `python main.py doctor`.", file=sys.stderr)
        return 1
    if sub_cmd in {"run", "bench", "score", "ipsae", "msa", "infer"}:
        package = f"{__package__}.scripts" if __package__ else "scripts"
        return importlib.import_module(f"{package}.{script_path.stem}").main(script_args)
    cmd = [sys.executable, str(script_path), *script_args]
    completed = subprocess.run(cmd)
    return completed.returncode


def main() -> int:
    argv = sys.argv[1:]
    if not argv:
        build_help_parser().print_help(sys.stderr)
        return 2
    if argv[0] in ("-h", "--help"):
        build_help_parser().print_help()
        return 0
    if argv == ["--version"]:
        print(f"structppi {config.__version__}")
        return 0
    sub_cmd = argv[0]
    if sub_cmd in config.CREATE_ALIASES:
        sub_cmd = "create"
    if sub_cmd not in SUBCOMMANDS:
        build_help_parser().print_help(sys.stderr)
        print(f"\n未知子命令: {sub_cmd}", file=sys.stderr)
        return 2
    return run_subcommand(sub_cmd, argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
