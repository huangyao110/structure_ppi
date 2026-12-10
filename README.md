# structure_ppi

双链蛋白质复合物的结构推理与界面评分工具。输入两份单链 FASTA，依次生成多序列比对（MSA）、用本地 CUDA 模型预测复合物结构，再汇总各模型的界面置信度。每一步的输出和日志归入同一个结果目录。

[快速开始](#快速开始) · [环境安装](#环境安装) · [MSA 服务与认证](#msa-服务与认证) · [分步运行](#分步运行) · [模型与参数](#模型与参数) · [结果与日志](#结果与日志) · [界面评分](#界面评分) · [常见问题](#常见问题)

## 快速开始

```bash
conda create -n structppi python=3.12 pip -y
conda activate structppi
git clone https://github.com/huangyao110/structure_ppi.git
cd structure_ppi
python -m pip install .
structppi doctor --model af2
```

看到 `Sample inference and scoring passed for af2` 表示当前环境已经在 GPU 上完成过一次 AF2 推理和评分。以后打开新终端，只需先运行 `conda activate structppi`，就可以从任意目录使用 `structppi`。

准备 `query.fa` 和 `target.fa`，每份 FASTA 各含一条蛋白质链。序列使用标准氨基酸字母，未知残基用 `X` 表示。序列可以换行，应省去比对间隙。一个结果目录对应一对输入链。

首次生成 A3M 时，项目会直连远程 MSA 服务。所用服务需要认证时，请在运行前配置授权账号。[MSA 服务与认证](#msa-服务与认证)

```bash
structppi run -q query.fa -t target.fa --model af2 --result-dir results/pair-ab
```

`run` 依次执行 **MSA → 推理 → 评分**。上面的命令使用 AlphaFold-Multimer v3。结构写入 `results/pair-ab/infer/af2/fold.cif`，评分汇总写入 `results/pair-ab/score/scores.csv`。中途失败后，用相同命令和结果目录继续。

## 环境安装

### Python 和 GPU

推荐 **Python 3.12**。主流程支持 Python 3.11 起，独立的 Python ESMFold2 两阶段命令使用 3.12。Conda 负责提供 Python 和 pip，`python -m pip install .` 会在当前环境安装项目、Python 依赖、上游预编译的 LocalFold 推理程序和 NVIDIA 数学库。安装新版本时，在更新后的仓库里重新执行这条 pip 命令。

Linux 预编译包支持 x86_64 和 aarch64，要求 glibc 2.28 或更高、NVIDIA T4 或更新的 GPU（计算能力 ≥ 7.5），以及 580 或更新的 NVIDIA 驱动。运行 `nvidia-smi` 可以查看驱动版本。权重下载与解压会用到系统的 `curl`、`gzip` 和 libzstd。使用预编译包可以省去 CUDA Toolkit 和编译器的安装。[LocalFold 预编译包与系统要求](https://pypi.org/project/localfold/0.1.4/)

### 用 doctor 验证安装

`structppi doctor` 在新安装中默认验证 AF2。它会检查当前 Python、GPU 和后端，用内置的两条短肽和本地 A3M 运行 MSA 复用、GPU 推理和评分。首次推理会下载所选模型缺少的权重，以后复用缓存。每次检查都会在 `./doctor-results/sample-*/` 生成新的结构、评分和三个阶段的日志。终端会显示实际路径，任一步失败都会返回非零退出码。

| 需求 | 命令 |
| --- | --- |
| 验证指定模型 | `structppi doctor --model af2` |
| 验证多个模型 | `structppi doctor --model af2 --model boltz-2`，也可用 `--model all` |
| 指定权重和样例结果的存放位置 | `structppi doctor --model af2 --weights-dir /data/weights --result-dir results/doctor` |
| 连同远程 MSA 服务一起验证 | 配好服务地址和认证后，运行 `structppi doctor --model af2 --live-msa` |
| 仅检查本地依赖和缓存 | `structppi doctor --quick`，适合暂时无法联网或 GPU 正忙时排查依赖 |

默认权重目录是 `~/.cache/localfold`。如果为 `doctor` 指定了 `--weights-dir`，之后的 `run` 和 `infer` 也使用相同参数。生成真实 MSA 的地址和账号可用 `--live-msa` 单独验证。默认样例可以在权重已缓存时离线运行。

### 已有环境和独立 ESMFold2

- 已有能工作的 CUDA 后端时，可用 `--cuda-dir /path/to/colabfold-cuda` 指定其目录。新装的 pip 环境优先使用自身的解释器和后端。
- 驱动较旧、需要从源码编译时，仓库仍提供 `python main.py create --model af2` 和原有别名 `check`、`creat`。要显式使用先前由 `create` 保存的环境，为后续命令设置 `STRUCTPPI_ENV_DIR` 指向含 `runtime.json` 的目录。[CUDA 后端编译说明](https://github.com/sokrypton/colabfold-cuda#install)
- 普通 `--model esmfold2` 使用同一套 CUDA 推理程序。需要单独运行 `esmfold2-embed` 或 `esmfold2-fold` 时，在 Python 3.12 环境中执行 `python -m pip install '.[esm-python]'`，再用 `structppi doctor --quick --with-esm-python` 检查 Python 接口。[Biohub ESM 安装说明](https://github.com/Biohub/esm#installation-of-esm-package)

### MSA 服务与认证

`msa` 和 `run` 使用项目自带的 HTTP 客户端，向远端服务提交搜索、等待完成并下载 A3M。所用服务须支持 Protenix MSA 协议，并在结果包中提供 `0.a3m`。[客户端实现](scripts/msa_client.py)

默认地址由 `scripts/config.py` 中的 `MSA_SERVER_URL` 提供。可以在 `msa` 或 `run` 命令中传入 `--msa-server`，也可以用 `MMSEQS_SERVICE_HOST_URL` 为当前终端设置地址。优先级为命令行参数、环境变量、配置文件。

服务要求 HTTP Basic 认证时，请使用 HTTPS 地址。在 Bash 中输入服务方提供的账号和密码，再在同一个终端运行项目。`read -s` 会隐藏密码输入。

```bash
read -r -p 'MSA username ' STRUCTPPI_MSA_USERNAME
read -r -s -p 'MSA password ' STRUCTPPI_MSA_PASSWORD
printf '\n'
export STRUCTPPI_MSA_USERNAME STRUCTPPI_MSA_PASSWORD
```

可以在单独的 MSA 步骤中验证服务，并让同一对输入中缺失的两条链同时发起搜索。将示例地址换成你已获准使用的服务地址。若使用配置中的地址，命令里可以省略 `--msa-server`。

```bash
structppi msa -q query.fa -t target.fa -n 2 \
  --msa-server https://msa.example.org/api/msa --result-dir results/pair-ab
```

### 项目配置

`scripts/config.py` 统一维护以下项目默认值。显式传入的 `--weights-dir`、`--cpu`、`--timeout` 和评分阈值等命令行选项优先。[config.py](scripts/config.py)

| 配置 | 用途 |
| --- | --- |
| `MSA_SERVER_URL` | 客户端直连的 MSA 服务地址。`--msa-server` 优先，其次是 `MMSEQS_SERVICE_HOST_URL`，最后是配置文件。 |
| `MSA_USERNAME_ENV`、`MSA_PASSWORD_ENV` | 需要 HTTP Basic 认证时，由运行环境提供 `STRUCTPPI_MSA_USERNAME` 和 `STRUCTPPI_MSA_PASSWORD`。 |
| `MODELS`、`CUDA_REVISION`、`WEIGHTS_DIR` | 模型版本、权重来源、CUDA 可执行文件、检查点和缓存位置。`create` 从源码编译时使用配置的 CUDA 修订，推理由 CUDA 后端按所选检查点加载权重。 |
| `RESULT_DIRS`、`STAGE_LOG_PATTERN`、`STRUCTURE_STEM`、`SCORES_FILENAME` | 结果目录内各阶段的相对路径、顶层日志、结构文件和评分汇总的名称。使用自定义布局时，分步命令应使用同一份配置。 |
| `MSA_WORKERS`、`MSA_TIMEOUT`、`MSA_HASH_DEPTH`、`SCORE_PAE_CUTOFF`、`SCORE_DISTANCE_CUTOFF` | MSA 与评分的默认参数。 |

## 分步运行

三个步骤使用同一个 `--result-dir`。以下示例假定 `inputs/` 包含 `query.fa` 和 `target.fa`。

```bash
structppi msa -q inputs/query.fa -t inputs/target.fa --result-dir results/pair-ab

structppi infer -q inputs/query.fa -t inputs/target.fa \
  --model af2 --result-dir results/pair-ab

structppi score --result-dir results/pair-ab
```

### 1. 生成或复用 MSA

`msa` 和 `run` 都会先检查结果目录的 `msa/`。A3M 的首条序列匹配时直接复用，只有缺失的序列才提交给配置的远程服务。两份文件中的相同序列共享一个 A3M。新 A3M 通过校验后写入缓存，`msa.log` 会列出复用数量以及 query 和 target 对应的路径。若其中一条生成失败，下次用同一目录重试时会保留已成功的结果。

两份 FASTA 各含一条序列时，`msa --result-dir` 和 `infer --result-dir` 会在 `inputs.json` 中记录并校验两条链的序列标识。路径和 FASTA 标题可以变更。更换任一条链时，请使用新的结果目录。多序列 MSA 和 `msa -i` 可用于准备共用的 MSA 缓存。

`msa -i` 也支持 FASTA、带序列列的 CSV 或包含这些文件的目录。生成的 A3M 按序列哈希保存，`hash_dir_map.tsv` 记录哈希到相对目录的映射。索引缺失或过期时，`msa` 和 `infer` 都可以按 `0.a3m` 的首条序列查找已有比对。

远程搜索由服务端执行。`msa -n`（`--cpu`）和 `run --msa-cpu` 设置客户端同时处理的任务数，默认是 4。实际并发数也受缺失的唯一序列数和服务端调度约束。`msa --timeout` 和 `run --msa-timeout` 限制单个任务从提交到下载的耗时，默认 3600 秒。

已有的 `0.a3m` 可在推理时通过 `-a3m` 或 `--msa-dir` 复用。两条链各自的 A3M 首条序列须与对应 FASTA 查询一致。

```bash
structppi infer -q query.fa -t target.fa --model af2 \
  -a3m /path/to/msa-cache --result-dir results/pair-ab
```

### 2. 运行结构推理

用 `--result-dir` 运行 `infer` 时，默认读取结果目录中的 `msa/`，输出到 `infer/`。用 `-o` 单独指定推理输出时，可以省略 MSA，直接用两条查询序列进行本地推理。

```bash
structppi infer -q query.fa -t target.fa --model af2 \
  -o results/sequence-only/infer
structppi score --result-dir results/sequence-only
```

`infer` 会尝试所选的每个模型。使用 `--result-dir` 重跑时，输入序列、A3M、后端和权重目录匹配的已完成预测会被复用。缺失和先前失败的模型会重新推理。终端会指出失败的模型。`run` 会继续汇总已有成功预测，并返回非零退出码。已有结果的设置与本次命令不匹配时，请使用新的结果目录。

### 3. 计算或重算评分

`score --result-dir` 默认从 `infer/` 读入预测。已有结构可重复打分，每组阈值的详细报告按完整阈值命名。`scores.csv` 汇总最近一次打分结果，包含 `pae_cutoff` 和 `dist_cutoff`，每次执行参数也记录在 `score.log`。

```bash
structppi score --result-dir results/pair-ab \
  --pae-cutoff 10 --dist-cutoff 10
```

已有 Boltz 或兼容布局的输出也可以直接评分。

```bash
structppi ipsae -i /path/to/predictions -o results/scores.csv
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
structppi run -q query.fa -t target.fa \
  --model af2 --model boltz-2 \
  --weights-dir /path/to/weights --result-dir results/pair-ab-multimodel
```

| `run` 参数 | 用途 |
| --- | --- |
| `-q`, `--query` / `-t`, `--target` | 两份单链蛋白质 FASTA。 |
| `-o`, `--output`, `--result-dir` | 统一的结果目录。 |
| `--model` | 模型名，可重复传入，或使用 `all`。 |
| `--cuda-dir` | 覆盖已配置的 colabfold-cuda 二进制目录。 |
| `--weights-dir` | 指定权重缓存目录。 |
| `--msa-server` | 指定兼容的远程 MSA 服务地址。 |
| `--msa-cpu` / `--msa-timeout` | MSA 并发任务数及单个任务超时秒数，默认 4 和 3600。 |
| `--pae-cutoff` / `--dist-cutoff` | ipSAE 报告的 PAE 和距离选项，默认均为 10 Å。 |

用 `structppi <命令> --help` 查看完整参数。项目还提供 `rename-msa`、`to-infer`、`to-infer-pairs` 和 `to-proteinx` 等输入处理命令，以及使用单独 Python 环境的 `esmfold2-embed` 和 `esmfold2-fold` 两阶段入口。

## 结果与日志

以下是一次成功 AF2 运行的主要文件。

```text
results/pair-ab/
├── msa.log
├── infer.log
├── score.log
├── inputs.json
├── msa/
│   ├── hash_dir_map.tsv
│   └── .../0.a3m
├── infer/
│   └── af2/
│       ├── fold.cif
│       ├── fold.pdb
│       ├── fold_confidences.json
│       ├── fold_summary_confidences.json
│       └── prediction.json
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
- 三个日志都位于结果目录顶层，记录生效参数、起止时间、耗时、标准输出、标准错误和退出码。上游没有生成可用结果时，依赖它的步骤标记为 `SKIPPED`。同目录再次执行会追加日志。[PLINK 日志示例](https://www.cog-genomics.org/plink/2.0/general_usage)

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
| `doctor` 找不到 CUDA 后端 | 激活安装项目的 Conda 环境，在仓库中运行 `python -m pip install .`，或用 `--cuda-dir` 指向包含该模型所需二进制文件的目录。 |
| `create` 无法自动准备 Toolkit | 检查 Conda、驱动版本以及安装日志。可用 `CUDA_HOME` 指定已安装的 Toolkit，或通过 `--cuda-dir` 复用编译结果。 |
| 安装 Toolkit 时 Conda 返回 HTTP 503 | `create` 会尝试从 NVIDIA 主频道安装同一版本。若两个频道都暂时不可用，待恢复后用原来的参数重跑 `create`。 |
| MSA 服务返回 HTTP 401 或 403 | 核对 `--msa-server` 和当前终端的授权账号。`doctor` 通过表示本地配置有效，远程访问权限在实际生成时验证。 |
| MSA 超时或缺少 `0.a3m` | 查看顶层 `msa.log`，确认服务任务状态和结果格式。重试同一结果目录会复用已校验成功的 A3M。 |
| CUDA 后端报告显存不足 | 查看 `infer.log` 和 `doctor` 的可用显存。显存占用随模型、链长度和比对规模变化。选择单个模型可单独定位失败。 |
| `score` 被标记为 `SKIPPED` | 查看前一阶段的日志。解决失败原因后，用相同命令和目录继续。 |
| `Model output already exists` | 为变更设置后的预测选择新结果目录。旧版生成的预测可以用 `score --result-dir` 直接打分。 |
| 权重下载失败或磁盘不足 | 用 `doctor --quick --weights-dir /path/to/weights` 查看缓存路径和剩余空间，再用 `run` 或 `infer` 的 `--weights-dir` 选择同一缓存。 |

### 运行测试

安装 pytest 后，在仓库根目录运行 `python -m pytest -q tests`。自动化测试用本地模拟的 MSA HTTP 服务和 CUDA 后端验证流程、日志、失败处理和评分输出，可在没有 GPU 的环境中运行。
