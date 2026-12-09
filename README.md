# structure_ppi

双链蛋白质复合物的结构推理与界面评分工具。输入两份单链 FASTA，依次生成多序列比对（MSA）、用本地 CUDA 模型预测复合物结构，再汇总各模型的界面置信度。每一步的输出和日志归入同一个结果目录。

[快速开始](#快速开始) · [环境安装](#环境安装) · [分步运行](#分步运行) · [模型与参数](#模型与参数) · [结果与日志](#结果与日志) · [界面评分](#界面评分) · [常见问题](#常见问题)

## 快速开始

```bash
git clone https://github.com/huangyao110/structure_ppi.git
cd structure_ppi
python main.py check
python main.py doctor
```

准备 `query.fa` 和 `target.fa`，每份 FASTA 各含一条蛋白质链。序列使用标准氨基酸字母，未知残基用 `X` 表示。序列可以换行，应省去比对间隙。一个结果目录对应一对输入链。

```bash
python main.py run -q query.fa -t target.fa --model af2 -o results/pair-ab
```

`run` 依次执行 **MSA → 推理 → 评分**。上面的命令使用 AlphaFold-Multimer v3。结构写入 `results/pair-ab/infer/af2/fold.cif`，评分汇总写入 `results/pair-ab/score/scores.csv`。

## 环境安装

### 系统要求

- Linux、NVIDIA GPU，计算能力 7.5 或更高，以及可工作的 NVIDIA 驱动。`nvidia-smi` 应能列出 GPU。
- 用于启动项目的 Python 3.11 或更高版本，且带有 `venv`。如需由 `check` 新建 Python 版 ESMFold2 环境，还需要 Python 3.12。
- 从源码编译 colabfold-cuda 需要 Git、Bash、支持 C++17 的 `g++` 和 CUDA Toolkit。Blackwell GPU（包括 RTX 50 系列）需要 CUDA 12.8 或更高版本。权重下载与解压需要 `curl`、`gzip` 和 libzstd。[colabfold-cuda 系统要求](https://github.com/sokrypton/colabfold-cuda#what-you-need)

### 安装和诊断

| 命令 | 作用 |
| --- | --- |
| `python main.py check` | 创建隔离的项目 Python 环境，复用或安装 Protenix 和 Python 版 ESMFold2，并编译 `cf-af2`、`cf-af3`、`cf-ef2`。也可复用已编译的后端。 |
| `python main.py doctor` | 探测 Python 包导入、Protenix MSA CLI、CUDA 二进制和 GPU 驱动，列出可用显存及权重缓存。本地必需项失败时返回非零退出码。 |

默认安装目录为 `~/.local/share/structppi-tools`。设置了 `XDG_DATA_HOME` 时，安装目录为其下的 `structppi-tools/`。`check` 保存运行环境配置，之后 `run` 和分步命令会自动使用已配置的解释器和后端。驱动和 CUDA Toolkit 由系统提供，推理权重由各模型后端首次使用时按需获取。[Protenix 安装说明](https://github.com/bytedance/Protenix/blob/main/docs/training_inference_instructions.md#installation) · [Biohub ESM 安装说明](https://github.com/Biohub/esm#installation-of-esm-package)

复用现有安装时，可按需传入下列参数。

```bash
python main.py check \
  --cuda-dir /opt/colabfold-cuda \
  --protenix /path/to/protenix/bin/protenix \
  --esm-python /path/to/esmfold2/bin/python
```

使用自定义安装目录时，为该次安装和后续命令设置同一个环境变量。

```bash
export STRUCTPPI_ENV_DIR="$HOME/structure-ppi-runtime"
python main.py check
python main.py doctor
```

`check` 和 `doctor` 也接受 `--env-dir`。`doctor --weights-dir /path/to/weights` 可以检查指定的权重缓存，默认检查 `~/.cache/localfold`。运行推理时，通过 `run` 或 `infer` 的 `--weights-dir` 使用同一缓存。`doctor` 的本地探测涵盖工具启动和依赖加载，远程 MSA 服务和特定输入的显存峰值在实际运行时验证。

## 分步运行

三个步骤使用同一个 `--result-dir`。以下示例假定 `inputs/` 包含 `query.fa` 和 `target.fa`。

```bash
python main.py msa -i inputs/ --result-dir results/pair-ab

python main.py infer -q inputs/query.fa -t inputs/target.fa \
  --model af2 --result-dir results/pair-ab

python main.py score --result-dir results/pair-ab
```

### 1. 生成或复用 MSA

`msa` 支持 FASTA、带序列列的 CSV 或包含这些文件的目录。生成的 A3M 按序列哈希保存，`hash_dir_map.tsv` 记录哈希到相对目录的映射。`run` 会为同一复合物准备输入，两条链序列相同时只安排一次 MSA。

默认后端是 Protenix，其 MSA 命令会将查询序列提交到配置的远程 MMseqs2 服务。已有的 `0.a3m` 可在推理时通过 `-a3m` 或 `--msa-dir` 复用。两条链各自的 A3M 首条序列须与对应 FASTA 查询一致。[Protenix MSA 说明](https://github.com/bytedance/Protenix/blob/main/docs/training_inference_instructions.md)

```bash
python main.py infer -q query.fa -t target.fa --model af2 \
  -a3m /path/to/msa-cache --result-dir results/pair-ab
```

### 2. 运行结构推理

用 `--result-dir` 运行 `infer` 时，默认读取结果目录中的 `msa/`，输出到 `infer/`。用 `-o` 单独指定推理输出时，可以省略 MSA，直接用两条查询序列进行本地推理。

```bash
python main.py infer -q query.fa -t target.fa --model af2 \
  -o results/sequence-only/infer
python main.py score --result-dir results/sequence-only
```

`infer` 会尝试所选的每个模型。完整的模型结果按模型名写入。某个模型失败时，成功模型的结果仍可用。可以用相同的结果目录和单独的 `--model` 补跑缺失的模型。已有模型目录会触发错误，以保护已有结构。

### 3. 计算或重算评分

`score --result-dir` 默认从 `infer/` 读入预测。已有结构可重复打分，评分参数随每次执行记录进 `score.log`。

```bash
python main.py score --result-dir results/pair-ab \
  --pae-cutoff 10 --dist-cutoff 10
```

已有 Boltz 或兼容布局的输出也可以直接评分。

```bash
python main.py ipsae -i /path/to/predictions -o results/scores.csv
```

## 模型与参数

| `--model` | 模型或检查点 | CUDA 后端 |
| --- | --- | --- |
| `af2` | AlphaFold-Multimer v3，`model_1_multimer_v3` | `cf-af2` |
| `boltz-2` | Boltz-2 | `cf-af3` |
| `opendde-v2` | OpenDDE-v2 | `cf-af3` |
| `mol-1` | Mol-1 | `cf-af3` |
| `esmfold2` | ESMFold2，ESM-C 6B | `cf-ef2` |

重复传入 `--model` 可以比较多个模型，`--model all` 运行表中的五个模型。CUDA 后端采用上游发布的权重和数值精度，分数会随模型、权重版本和输入而变化。AF2 参数采用 CC BY 4.0 许可，其余模型权重使用各自上游的条款。[colabfold-cuda 权重说明](https://github.com/sokrypton/colabfold-cuda#weights-and-their-terms) · [AlphaFold 参数许可](https://github.com/google-deepmind/alphafold#model-parameters)

```bash
python main.py run -q query.fa -t target.fa \
  --model af2 --model boltz-2 \
  --weights-dir /path/to/weights -o results/pair-ab-multimodel
```

| `run` 参数 | 用途 |
| --- | --- |
| `-q`, `--query` / `-t`, `--target` | 两份单链蛋白质 FASTA。 |
| `-o`, `--output`, `--result-dir` | 统一的结果目录。 |
| `--model` | 模型名，可重复传入，或使用 `all`。 |
| `--cuda-dir` | 覆盖已配置的 colabfold-cuda 二进制目录。 |
| `--weights-dir` | 指定权重缓存目录。 |
| `--protenix` | 覆盖已配置的 Protenix 可执行文件。 |
| `--msa-cpu` / `--msa-timeout` | MSA 并发任务数及单个任务超时秒数，默认 4 和 3600。 |
| `--pae-cutoff` / `--dist-cutoff` | ipSAE 报告的 PAE 和距离选项，默认均为 10 Å。 |

用 `python main.py <命令> --help` 查看完整参数。项目还提供 `rename-msa`、`to-infer`、`to-infer-pairs` 和 `to-proteinx` 等输入处理命令，以及使用单独 Python 环境的 `esmfold2-embed` 和 `esmfold2-fold` 两阶段入口。

## 结果与日志

以下是一次成功 AF2 运行的主要文件。

```text
results/pair-ab/
├── msa.log
├── infer.log
├── score.log
├── msa/
│   ├── query_target.fasta
│   ├── hash_dir_map.tsv
│   └── .../0.a3m
├── infer/
│   └── af2/
│       ├── fold.cif
│       ├── fold.pdb
│       ├── fold_confidences.json
│       └── fold_summary_confidences.json
└── score/
    ├── scores.csv
    └── af2/
        ├── fold_10_10.txt
        ├── fold_10_10_byres.txt
        └── fold_10_10.pml
```

- `fold.cif` 是预测结构。AF2 和 ESMFold2 也会保留原始 `fold.pdb`。
- `fold_confidences.json` 包含 PAE 矩阵及模型支持的置信度信息。`fold_summary_confidences.json` 包含模型提供的 pTM、ipTM 等摘要。
- `scores.csv` 每个模型一行。各模型的评分子目录包含逐链对结果、逐残基报告和 PyMOL 脚本。
- 三个日志都位于结果目录顶层，记录生效参数、起止时间、耗时、标准输出、标准错误和退出码。运行失败时，后续步骤标记为 `SKIPPED`。同目录再次执行会追加日志。[PLINK 日志示例](https://www.cog-genomics.org/plink/2.0/general_usage)

## 界面评分

| CSV 列 | 含义 |
| --- | --- |
| `ipsae` | 基于跨链预测对齐误差（PAE）的界面置信度。 |
| `pdockq`, `pdockq2` | 基于预测结构和置信度估算的对接质量指标。旧列名 `pdcokq` 与 `pdockq` 对应。 |
| `lis` | 使用 PAE ≤ 12 Å 的跨链残基对计算局部相互作用评分。 |
| `clis` | 在 LIS 的基础上使用 Cβ 间距 ≤ 8 Å 的接触，甘氨酸使用 Cα。 |
| `ilis` | 双向汇总后的 LIS 与 cLIS 的几何平均。 |
| `reactifptm` | 将 PAE 转成 TM 分数，在 Cβ 间距 < 8 Å 的跨链接触上计分，取两个方向中的最大值。 |
| `ipsae_error` | 评分失败时记录原因。 |

CSV 也保留后端提供的原始置信度摘要。对于旧的多链输入，CSV 汇总首个链对，逐链对报告保留全部链对。[ipSAE 实现](https://github.com/DunbrackLab/IPSAE) · [pDockQ2 论文](https://doi.org/10.1093/bioinformatics/btad424) · [AFM-LIS 实现](https://github.com/flyark/AFM-LIS) · [ReactifpTM 论文](https://doi.org/10.1093/bioinformatics/btag862)

## 常见问题

| 问题 | 排查方法 |
| --- | --- |
| `doctor` 找不到 CUDA 后端 | 运行 `check` 编译后端，或用 `--cuda-dir` 指向含 `cf-af2`、`cf-af3` 和 `cf-ef2` 的编译目录。 |
| MSA 服务报错或缺少 `0.a3m` | 查看顶层 `msa.log`。远程服务报错时可以待服务恢复后重试，也可以用已有 A3M 直接运行 `infer`。 |
| CUDA 后端报告显存不足 | 查看 `infer.log` 和 `doctor` 的可用显存。显存占用随模型、链长度和比对规模变化。选择单个模型可单独定位失败。 |
| `score` 被标记为 `SKIPPED` | 查找前一阶段的失败日志。若部分模型已完成，可以用 `score --result-dir` 汇总已有结果。 |
| `Model output already exists` | 为新预测选择新的结果目录，或只指定尚未完成的模型。已有结果可以直接重打分。 |
| 权重下载失败或磁盘不足 | 用 `doctor --weights-dir` 查看缓存路径和剩余空间，再用 `run` 或 `infer` 的 `--weights-dir` 选择同一缓存。 |

### 运行测试

安装 pytest 后，在仓库根目录运行 `python -m pytest -q tests`。自动化测试用模拟的 Protenix 和 CUDA 后端验证流程、日志、失败处理和评分输出，可在没有 GPU 的环境中运行。
