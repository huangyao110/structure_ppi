# structure_ppi

双链蛋白质复合物的结构推理与界面评分工具。输入两份单链 FASTA，依次生成多序列比对（MSA）、用本地 CUDA 模型预测复合物结构，再汇总各模型的界面置信度。每一步的输出和日志归入同一个结果目录。

[快速开始](#快速开始) · [环境安装](#环境安装) · [更新已安装的包](#更新已安装的包) · [MSA 服务与认证](#msa-服务与认证) · [分步运行](#分步运行) · [模型与参数](#模型与参数) · [结果与日志](#结果与日志) · [界面评分](#界面评分) · [常见问题](#常见问题)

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

首次生成 A3M 时，项目会把缺少比对的序列提交到 ColabFold 公共服务。某条序列超时或失败时，项目会自动把这条序列提交到 DeepFold plmMSA。两项公共服务均支持匿名使用。[MSA 服务与认证](#msa-服务与认证)

```bash
structppi run -q query.fa -t target.fa --model af2 --result-dir results/pair-ab
```

`run` 依次执行 **MSA → 推理 → 评分**。上面的命令使用 AlphaFold-Multimer v3。结构写入 `results/pair-ab/infer/af2/fold.cif`，评分汇总写入 `results/pair-ab/score/scores.csv`。中途失败后，用相同命令和结果目录继续。

## 环境安装

### Python 和 GPU

推荐 **Python 3.12**。主流程支持 Python 3.11 起，独立的 Python ESMFold2 两阶段命令使用 3.12。Conda 负责提供 Python 和 pip，`python -m pip install .` 会在当前环境安装项目、Python 依赖、上游预编译的 LocalFold 推理程序和 NVIDIA 数学库。

Linux 预编译包支持 x86_64 和 aarch64，要求 glibc 2.28 或更高、NVIDIA T4 或更新的 GPU（计算能力 ≥ 7.5），以及 580 或更新的 NVIDIA 驱动。运行 `nvidia-smi` 可以查看驱动版本。权重下载与解压会用到系统的 `curl`、`gzip` 和 libzstd。使用预编译包可以省去 CUDA Toolkit 和编译器的安装。[LocalFold 预编译包与系统要求](https://pypi.org/project/localfold/0.1.4/)

### 更新已安装的包

激活安装 structppi 的 Conda 环境后，可以在任意目录更新到 GitHub `main` 分支的最新提交，并查看版本。

```bash
conda activate structppi
structppi update
structppi --version
```

如果旧版提示「未知子命令: update」，在同一环境中执行下面的命令完成首次升级。此后直接运行 `structppi update`。

```bash
python -m pip install --upgrade "git+https://github.com/huangyao110/structure_ppi.git@main"
```

使用独立 Python ESMFold2 命令的用户可运行 `structppi update --with-esm-python` 来一并更新可选依赖。直接运行仓库中 `python main.py` 的用户，可在仓库目录执行 `git pull --ff-only origin main` 更新源码。

### 用 doctor 验证安装

`structppi doctor` 在新安装中默认验证 AF2。它会检查当前 Python、GPU 和后端，用内置的两条短肽和本地 A3M 运行 MSA 复用、GPU 推理和评分。首次推理会下载所选模型缺少的权重，以后复用缓存。每次检查都会在 `./doctor-results/sample-*/` 生成新的结构、评分和三个阶段的日志。终端会显示实际路径，任一步失败都会返回非零退出码。

| 需求 | 命令 |
| --- | --- |
| 验证指定模型 | `structppi doctor --model af2` |
| 验证多个模型 | `structppi doctor --model af2 --model boltz-2`，也可用 `--model all` |
| 指定权重和样例结果的存放位置 | `structppi doctor --model af2 --weights-dir /data/weights --result-dir results/doctor` |
| 连同远程 MSA 服务一起验证 | 运行 `structppi doctor --model af2 --live-msa`，使用与 `run` 相同的服务顺序 |
| 仅检查本地依赖和缓存 | `structppi doctor --quick`，适合暂时无法联网或 GPU 正忙时排查依赖 |

默认权重目录是 `~/.cache/localfold`。如果为 `doctor` 指定了 `--weights-dir`，之后的 `run` 和 `infer` 也使用相同参数。生成真实 MSA 的地址和账号可用 `--live-msa` 单独验证。默认样例可以在权重已缓存时离线运行。

### 已有环境和独立 ESMFold2

- 已有能工作的 CUDA 后端时，可用 `--cuda-dir /path/to/colabfold-cuda` 指定其目录。新装的 pip 环境优先使用自身的解释器和后端。
- 驱动较旧、需要从源码编译时，仓库仍提供 `python main.py create --model af2` 和原有别名 `check`、`creat`。要显式使用先前由 `create` 保存的环境，为后续命令设置 `STRUCTPPI_ENV_DIR` 指向含 `runtime.json` 的目录。[CUDA 后端编译说明](https://github.com/sokrypton/colabfold-cuda#install)
- 普通 `--model esmfold2` 使用同一套 CUDA 推理程序。需要单独运行 `esmfold2-embed` 或 `esmfold2-fold` 时，在 Python 3.12 环境中执行 `python -m pip install '.[esm-python]'`，再用 `structppi doctor --quick --with-esm-python` 检查 Python 接口。[Biohub ESM 安装说明](https://github.com/Biohub/esm#installation-of-esm-package)

### MSA 服务与认证

`msa` 和 `run` 默认先请求 `https://api.colabfold.com`。提交、轮询、下载或 A3M 校验失败时，自动改用 `https://plmmsa.deepfold.org/v2/colabfold/plmmsa` 重试该序列。任一服务成功后即可继续，两者均失败时命令返回非零。可在 `msa.log` 查看服务地址、失败原因、重试和最终来源。[ColabFold](https://github.com/sokrypton/ColabFold#faq) · [DeepFold plmMSA](https://github.com/DeepFoldProtein/plmMSA#drop-in-msa-server-for-folding-engines)

如果希望序列只发给指定的服务，在 `msa` 或 `run` 命令中传入 `--msa-server`，或设置环境变量 `MMSEQS_SERVICE_HOST_URL`。命令行参数优先。客户端读取 gzip 压缩或未压缩的 tar，将 UniRef 和可用的环境库比对合并为缓存中的 `0.a3m`，并支持直接提供 `0.a3m` 的兼容服务。[客户端实现](scripts/msa_client.py)

自定义服务要求 HTTP Basic 认证时，请使用 HTTPS 地址。在 Bash 中输入该服务提供的账号和密码，再在同一个终端运行项目。两个内置公共服务始终使用匿名请求。`read -s` 会隐藏密码输入。

```bash
read -r -p 'MSA username ' STRUCTPPI_MSA_USERNAME
read -r -s -p 'MSA password ' STRUCTPPI_MSA_PASSWORD
printf '\n'
export STRUCTPPI_MSA_USERNAME STRUCTPPI_MSA_PASSWORD
```

下面的例子只使用指定的服务。将示例地址换成自己的服务地址。要启用默认的自动切换，省略 `--msa-server` 并取消 `MMSEQS_SERVICE_HOST_URL` 设置。

```bash
structppi msa -i query.fa target.fa -n 2 \
  --msa-server https://msa.example.org/api/msa --result-dir results/pair-ab
```

### 项目配置

`scripts/config.py` 统一维护以下项目默认值。显式传入的 `--weights-dir`、`--cpu`、`--timeout` 和评分阈值等命令行选项优先。[config.py](scripts/config.py)

| 配置 | 用途 |
| --- | --- |
| `MSA_SERVER_URL`、`MSA_FALLBACK_URL` | 默认主服务及备用服务。显式指定地址时只使用该地址。 |
| `MSA_USERNAME_ENV`、`MSA_PASSWORD_ENV` | 需要 HTTP Basic 认证时，由运行环境提供 `STRUCTPPI_MSA_USERNAME` 和 `STRUCTPPI_MSA_PASSWORD`。 |
| `MODELS`、`CUDA_REVISION`、`WEIGHTS_DIR` | 模型版本、权重来源、CUDA 可执行文件、检查点和缓存位置。`create` 从源码编译时使用配置的 CUDA 修订，推理由 CUDA 后端按所选检查点加载权重。 |
| `MODELS[模型名].inference_defaults` | 每个 CUDA 模型的默认推理参数。命令行 `--seed` 可覆盖其中的随机种子。 |
| `RESULT_DIRS`、`STAGE_LOG_PATTERN`、`STRUCTURE_STEM`、`SCORES_FILENAME` | 结果目录内各阶段的相对路径、顶层日志、结构文件和评分汇总的名称。使用自定义布局时，分步命令应使用同一份配置。 |
| `MSA_WORKERS`、`MSA_TIMEOUT`、`MSA_HASH_DEPTH`、`SCORE_PAE_CUTOFF`、`SCORE_DISTANCE_CUTOFF` | MSA 与评分的默认参数。 |

## 分步运行

三个步骤使用同一个 `--result-dir`。以下示例假定 `inputs/` 包含 `query.fa` 和 `target.fa`。

```bash
structppi msa -i inputs/query.fa inputs/target.fa --result-dir results/pair-ab

structppi infer -q inputs/query.fa -t inputs/target.fa \
  --model af2 --result-dir results/pair-ab

structppi score --result-dir results/pair-ab
```

### 1. 生成或复用 MSA

`msa` 只需一个输入选项 `-i`。可以传一个文件（`-i proteins.fa`）、多个文件（`-i query.fa target.fa`），也可以传目录（`-i inputs/`）。文件和目录可混用。目录读取其一级目录下的 `.fa`、`.faa`、`.fasta` 和 `.csv` 文件，CSV 的序列列名为 `sequence` 或 `seq`。

所有输入按序列内容去重。`msa` 和 `run` 会先检查结果目录的 `msa/`，只向服务提交缓存中缺少的序列。每条成功返回的 A3M 都会校验并保存，重试时可以复用。`msa.log` 记录复用数量和序列对应的 A3M 路径。

`msa -i` 生成的缓存可供不同链对共用。`infer` 和 `run` 使用 `-q/-t` 指定要预测的两条链，并在结果目录的 `inputs.json` 中记录和校验这对输入。更换链对时，请为推理使用新的结果目录。`hash_dir_map.tsv` 记录每条序列的哈希和对应的 A3M 目录。索引缺失或过期时仍可按 `0.a3m` 的首条序列查找。

公共 ColabFold 要求从单一 IP 串行提交，因此使用默认服务时，每次运行逐条处理序列。同一出口 IP 下请依次运行各批任务。指定其他服务时，`msa -n`（`--cpu`）和 `run --msa-cpu` 设置最大并发数，默认 4。`msa --timeout` 和 `run --msa-timeout` 对每条序列的每个服务分别计时，默认各 3600 秒。主服务超时后，备用服务获得完整的超时时间。[ColabFold 公共服务使用说明](https://github.com/sokrypton/ColabFold#faq)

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

`infer` 会尝试每个模型和种子组合。使用 `--result-dir` 重跑时，输入序列、A3M、后端、权重目录及推理参数均匹配的预测会被复用。失败和缺失的组合会重新推理。部分组合失败时，`run` 会汇总成功的预测并返回非零退出码。旧版 `prediction.json` 缺少推理参数的结果仍可评分。要在同一目录补做有参数记录的预测，可显式指定 `--seed`。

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

### 推理默认值和随机种子

下表列出项目显式传给 CUDA 后端的参数。其他选项沿用所用后端和检查点的设置。默认值可在各模型的 `inference_defaults` 中查看和修改。[config.py](scripts/config.py)

| 模型 | 默认 seed | 其他显式参数 |
| --- | ---: | --- |
| AF2 | 0 | 3 次 recycle，最多 512 个 MSA 聚类中心、1024 条额外序列 |
| Boltz-2、OpenDDE-v2、Mol-1 | 42 | 3 次 recycle，每个种子 1 个扩散样本，200 个扩散步 |
| ESMFold2（CUDA） | 0 | 主干运行 4 遍，扩散调度设为 200 步 |

用多个种子重复同一对链的预测时，在 `run` 或 `infer` 后加 `--seed` 和种子列表。下面的命令共用一份 MSA，运行三次 Boltz-2 推理。

```bash
structppi run -q query.fa -t target.fa --model boltz-2 \
  --seed 11 22 33 --result-dir results/replicates
```

三份结构分别位于 `infer/boltz-2_seed-11/`、`infer/boltz-2_seed-22/`、`infer/boltz-2_seed-33/`。在相同命令中追加种子即可补跑。省略 `--seed` 时使用模型默认值，输出到 `infer/<模型名>/`。AF2 的种子控制 MSA 抽样，尤其在比对较浅时，不同种子可能产生相同结构。

使用 `--result-dir` 时，顶层的 `infer.log` 按预测记录检查点和生效的模型参数。每个成功预测的子目录也有一份 `prediction.json`，其中的 `parameters` 可供脚本读取。`score/scores.csv` 的 `model` 和 `seed` 列可用于比较多次推理。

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
| `--msa-server` | 将请求限定到一个指定的兼容服务。省略时使用配置或默认服务顺序。 |
| `--msa-cpu` / `--msa-timeout` | 最大并发数和单条序列在每个服务上的超时秒数。默认公共服务串行，每个服务默认 3600 秒。 |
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
- `scores.csv` 每个预测一行。对应的评分子目录包含逐链对结果、逐残基报告和 PyMOL 脚本。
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
| MSA 服务返回 HTTP 401 或 403 | 查看 `msa.log` 中服务端返回的原因。若提示新任务已关闭，可复用缓存或通过 `--msa-server` 指定可接单的兼容服务。若提示需要认证，核对该服务的授权账号。 |
| MSA 超时或缺少 `0.a3m` | 查看顶层 `msa.log`，确认服务任务状态和结果格式。重试同一结果目录会复用已校验成功的 A3M。 |
| CUDA 后端报告显存不足 | 查看 `infer.log` 和 `doctor` 的可用显存。显存占用随模型、链长度和比对规模变化。选择单个模型可单独定位失败。 |
| `score` 被标记为 `SKIPPED` | 查看前一阶段的日志。解决失败原因后，用相同命令和目录继续。 |
| `Model output already exists` | 为变更设置后的预测选择新结果目录。旧版生成的预测可以用 `score --result-dir` 直接打分。 |
| 权重下载失败或磁盘不足 | 用 `doctor --quick --weights-dir /path/to/weights` 查看缓存路径和剩余空间，再用 `run` 或 `infer` 的 `--weights-dir` 选择同一缓存。 |

### 运行测试

安装 pytest 后，在仓库根目录运行 `python -m pytest -q tests`。自动化测试用本地模拟的 MSA HTTP 服务和 CUDA 后端验证流程、日志、失败处理和评分输出，可在没有 GPU 的环境中运行。
