# structppi

给定两条蛋白质序列，`structppi` 可以生成或复用多序列比对（MSA），在本地 GPU 上预测复合物结构，并计算链间界面评分。一次运行使用一个结果目录，同一对链可以用多个模型和随机种子重复预测。只看残基接触时，用 `screen --contacts` 直接提取两条链之间的接触概率，跳过三维结构生成。

[快速开始](#快速开始) · [命令](#命令速查) · [导出](#导出外部程序的输入) · [ESMFold2](#esmfold2-模型) · [SimpleFold2](#simplefold2-模型) · [链间接触图](#链间接触图) · [筛选](#初筛与复筛) · [筛选评估](#离线评估初筛) · [多卡](#单机多-gpu-推理) · [升级](#更新已安装的包) · [模型与随机种子](#模型与参数) · [结果与日志](#结果与日志) · [分步运行](#分步运行) · [带标签的蛋白对](#带标签的蛋白对) · [DockQ 基准比较](#dockq-基准比较) · [可选的无序末端裁剪](#可选的无序末端裁剪) · [界面评分](#界面评分) · [常见问题](#常见问题)

## 快速开始

**模型名称已更正。** `af2m` 选择 AlphaFold-Multimer v3，`af2` 选择 AlphaFold2 单体版 pTM。复现旧版多聚体实验时，请把命令中的 `--model af2` 改为 `--model af2m`。历史结果以 `prediction.json` 中的 `checkpoint` 为准。

### 环境安装

推荐在带 NVIDIA GPU 的 Linux 机器上使用 **Python 3.12**。在准备使用的 Python 环境中安装一次，即可用 `--model` 选择模型。已克隆仓库时也可以用 `python -m pip install .` 安装当前源码。

```bash
python -m pip install "git+https://github.com/huangyao110/structure_ppi.git@main"
structppi models install --model af2m
structppi doctor --quick
```

默认权重目录是 `~/weights/structppi`。`pip install` 安装程序，`models install` 把所选模型推理所需的权重直接装到此目录，无需启动 GPU 推理。跳过预下载时，首次推理会在同一目录补齐所缺文件。运行 `structppi models` 可查看当前路径和模型列表。

```bash
structppi models install --model af2m boltz-2 ptx ptxm --weights-dir /data/weights
structppi models install --model sf2 --sf-version 3b
structppi doctor --quick --model all
```

第一条命令成功后，后续安装、诊断和推理会沿用 `/data/weights`。可用 `structppi models install --model all` 安装全部默认推理权重。SimpleFold2 的其他规格需分别选择 `--sf-version`。Protenix Mini 还需要支持 Mini 的 CUDA 后端，见下文的 `doctor create` 命令。

- 路径优先级从高到低依次为本次命令的 `--weights-dir`、环境变量 `STRUCTPPI_WEIGHTS_DIR`、上次安装保存的路径和默认路径。普通推理和诊断的 `--weights-dir` 只对本次命令生效。显式指定的模型文件、语言模型和兼容选项 `--cache-dir` 仍可单独覆盖相应组件。
- `models install` 与 `doctor create` 在指定目录安装成功后，将绝对路径写入当前受管环境的 `weights-dir` 文件，通常位于 `~/.local/share/structppi-tools/`。安装其他模型时沿用同一目录即可。目录内的 `af3am-*`、`model` 和 `model-multimer` 供 LocalFold 使用，`simplefold2_*` 供 Apple 模型使用，`models--*` 保存语言模型和 Python 后端的 Hugging Face 快照。
- 升级后可执行 `models install` 导入可复用的旧缓存。程序保留旧文件，同一文件系统优先使用硬链接，跨盘时复制。请勿手工原地修改权重。切换目录可能触发已有结果的权重一致性检查，建议新任务使用独立结果目录。
- `doctor create --model ...` 默认在创建环境时一并安装所选权重。只需要准备程序时可加 `--skip-weights`。安装器只下载当前后端所需的版本，额外存档的原始或量化文件不参与自动切换。

ESMFold2 的推理程序随包安装。首次使用 SimpleFold2、DockQ 评分或末端裁剪时，StructPPI 会按需准备相应的依赖，首次使用各模型时还会下载缺少的权重。请为第一次运行留出网络、磁盘空间和准备时间。`doctor` 和 `doctor --quick` 都会检查本地依赖、裁剪组件和权重缓存。加上 `--quick` 后，检查结束即退出，跳过权重下载、样例推理和评分。`run --dry-run` 只预览任务。

`doctor` 自带两条短肽和对应的 A3M，首次运行会下载缺少的模型权重。看到 `Sample inference and scoring passed for af2m`，就可以在 `doctor-results/sample-*/` 查看这次 GPU 推理的结构和评分。

<details>
<summary>系统要求和其他环境检查</summary>

主流程支持 Python 3.11 及以上版本。Linux 预编译包支持 x86_64 和 aarch64，需要 glibc 2.28 或更新版本、计算能力 ≥ 7.5 的 NVIDIA GPU（如 T4）和 580 或更新的驱动。用 `nvidia-smi` 查看驱动版本。权重下载和解压需要系统提供 `curl`、`gzip` 和 libzstd。[LocalFold 预编译包说明](https://pypi.org/project/localfold/0.1.4/)

| 想检查什么 | 命令 |
| --- | --- |
| Python、GPU、依赖和本地权重缓存 | `structppi doctor --quick` |
| 从远程 MSA 到最终评分的完整流程 | `structppi doctor --model af2m --live-msa` |
| 分别验证单体版和多聚体版 | `structppi doctor --model af2 af2m` |
| 指定权重缓存和样例结果目录 | `structppi doctor --model af2m --weights-dir /data/weights -o results/doctor` |


</details>

### 预测一对蛋白质链

**配对预测统一使用 `-i pairs.tsv -o 结果目录`。** `run`、`infer`、`screen`、`bench pairs` 和 `trim` 都逐行读取同一份表。前两列直接填氨基酸序列，可加第三列 `label`（0 或 1）。表头可省略。每行只处理指定的配对。旧的预测参数 `-q`、`-t` 和 `--fasta` 已移除。`bench structure` 仍读取参考结构。

将下列内容保存为 `pairs.tsv`，列之间用制表符分隔。序列使用标准氨基酸字母，未知残基写作 `X`，去掉比对间隙。

```tsv
protein1	protein2
AEKLAEELAKKLAE	GSVTQANLSTGQVA
```

```bash
structppi run -i pairs.tsv --model af2m -o results/pair-ab
```

除 `screen --contacts` 和 `bench pairs --mode concat` 默认只用序列外，支持多序列比对（MSA）的模型默认使用 MSA。`esmfold2-fast` 和 `esmfold2.1-fast` 只使用序列，单独运行时跳过比对。`run`、`bench pairs`、`bench structure` 和 `screen` 会把缓存中缺少的序列提交给配置的 [MSA 服务](#msa-服务与认证)。**未配置服务时会使用公共服务。** 仅使用本地比对请加 `--msa-offline`，只用序列推理请加 `--no-msa`。独立的 `infer` 只读取已有比对。

`run` 先准备 MSA，再启动推理。每份预测保存或复用后就可以开始评分，同时 GPU 继续运行后续任务。运行后先打开结果目录顶层的 `summary.tsv`。其中的 `af2m.structure` 可直接定位代表结构，`tasks.tsv` 记录每个模型和种子的进度、错误及缓存复用情况。

### 先预览任务数量

`run --dry-run` 按表中行数、去重后的有序配对数、所选模型和种子统计任务量。预览只读取输入文件，可以省略结果目录。

```bash
structppi run -i pairs.tsv --model af2m boltz-2 --seed 1 2 3 --dry-run
```

若表中有 6 个不同的有序配对，上面的两个模型和三个种子共需要 36 次预测。单行输入保留单对目录结构，多行自动启用批处理。

```bash
structppi run -i pairs.tsv --model af2m boltz-2 \
  --seed 1 2 3 --devices 0,1 --result-dir results/direct
```

批量 `run`、`infer` 和 `screen` 只运行表中列出的有序配对。重复配对复用第一次出现的 `canonical_pair`，A+B 与 B+A 独立处理。结果目录下的 `pairs.tsv` 按行记录配对编号、原序列、标签和对应的 `canonical_pair`。`pair_plan.json` 保存输入顺序和摘要。更换输入或从旧的 FASTA 全组合任务迁移时请使用新目录。

| 批处理输出 | 用途 |
| --- | --- |
| `msa/` | 全批次共用，每条唯一序列只需准备一次比对 |
| `pairs/<pair>/` | 批量 `run` 的双链 FASTA、预测、评分快照和单对报告 |
| `pair_tasks.tsv` | 每个实际执行的候选、模型、种子的状态、失败原因和相对结构路径 |
| `batch_metrics.json` | 本次调用的墙钟时间、分配的 GPU 小时、完成数、复用数和每 GPU 小时新完成的预测数 |

同一批次的预测共享后端耗时，不能累加任务行的 `infer_seconds` 来估计总时间。重跑原命令可复用通过校验的预测。

## 命令速查

每个命令的 `--help` 都有示例，查看帮助无需启动模型。下表假设已准备好对应的输入文件。尚未安装命令行入口时，可在仓库根目录将 `structppi` 换成 `python main.py`。

| 用途 | 命令示例 |
| --- | --- |
| 列出模型、别名和权重目录 | `structppi models` |
| 安装指定模型的权重 | `structppi models install --model af2m boltz-2` |
| 预测复合物并评分 | `structppi run -i pairs.tsv --model af2m -o results/pair` |
| [只提取链间接触图](#链间接触图) | `structppi screen --contacts -i pairs.tsv -o results/contacts` |
| 按 ipTM 初筛 | `structppi screen -i pairs.tsv -o results/screen` |
| [带标签的蛋白对评分](#带标签的蛋白对) | `structppi bench pairs -i pairs.tsv -o scores.tsv` |
| [按最大链间接触概率评分](#按最大链间接触概率评分) | `structppi bench pairs -i pairs.tsv --mode concat -o contacts.tsv` |
| [用参考结构评估 DockQ](#dockq-基准比较) | `structppi bench structure -i refs/ -o results/bench` |
| [离线评估初筛](#离线评估初筛) | `structppi bench screen -i results/screen --labels labels.tsv` |
| 准备或复用比对 | `structppi msa -i pairs.tsv -o alignments` |
| 合并已有比对目录 | `structppi msa add --msa-dir msa1 msa2 --msa-out merged` |
| 批量裁剪并导出配对表和 MSA | `structppi trim -i pairs.tsv --msa-dir alignments -o trimmed` |
| 只做结构预测 | `structppi infer -i pairs.tsv --model af2m --msa-dir alignments -o predictions` |
| 对已有结果评分 | `structppi score --result-dir results/pair` |
| 导出 ProteinX 输入 | `structppi export -i pairs.tsv --msa-dir alignments -o inputs.json` |
| 检查本机环境 | `structppi doctor --quick` |
| 创建受管环境 | `structppi doctor create --model af2m` |
| 更新已安装的包 | `structppi update` |

旧脚本仍可使用 `bench -i ...`，程序根据文件类型选择表格评分或结构基准。离线评估需要明确使用 `bench screen`。使用 `structppi bench --help` 查看三种模式，使用 `structppi bench pairs --help` 等命令查看各自的参数。

### 更新已安装的包

在使用 structppi 的 Python 环境中执行下列命令。升级程序会校验 GitHub `main` 的提交版本。SimpleFold2 和 DockQ 的依赖版本不变时复用原环境，有变化时首次运行自动准备新环境。权重缓存与程序安装目录分开。

```bash
structppi update
structppi --version
```

如果旧版提示「未知子命令: update」，先通过 pip 完成首次升级。此后即可使用 `structppi update`。

```bash
python -m pip install --upgrade "git+https://github.com/huangyao110/structure_ppi.git@main"
```

`python main.py update` 也会升级当前 Python 环境中的软件包，随后可直接用 `structppi` 运行新版。若继续通过本地源码 `python main.py` 运行，请在克隆目录执行 `git pull --ff-only origin main` 同步源码。

## SimpleFold2 模型

`simplefold2` 可以单独运行，也可以与 AF2M 等模型一起运行。`infer`、`run`、带标签的蛋白对评分和 DockQ 结构基准都接受 `--model simplefold2`。`simplefoldv2`、`simplefold-v2` 和 `sf2` 是同一模型的别名，输出统一使用 `simplefold2`。

默认使用 **3B** 和种子 42。Apple 只用标准 3B 的结构训练和评估置信模型，依赖 ipTM 排序时建议先用这个版本。需要比较速度时可选 `--sf-version 850m`、`410m` 或 `155m`，也支持 `3b-pdbonly`。不同版本共用置信模型和语言模型，减小结构主干对总耗时的影响取决于任务。建议用自己的带标签数据比较召回率和每小时完成的配对数。[Apple 置信度说明](https://github.com/apple-aiml-research/ml-simplefold/blob/68e42288b5b29967f73e1bb71b0d34f06ce602e8/README.md#confidence-scores) · [权重许可](https://github.com/apple-aiml-research/ml-simplefold/blob/68e42288b5b29967f73e1bb71b0d34f06ce602e8/LICENSE_MODEL)

```bash
# 单独预测，默认 3B
structppi run -i pairs.tsv --model simplefold2 -o results/sf2

# 用较小的主干做初筛
structppi screen -i pairs.tsv --sf-version 155m --top-k 10 -o results/screen-155m

# 在同一份带标签数据上比较两个模型
structppi bench pairs -i pairs.tsv --model af2m simplefold2 --sf-version 850m -o results/bench-850m

# 单独评估减少采样步数后，初筛速度与召回率的变化
structppi bench pairs -i pairs.tsv --model simplefold2 --sf-steps 50 -o results/bench-3b-50
```

`--sf-steps` 控制 SimpleFold2 的扩散步数。官方版本默认 200 步。减少步数会改变坐标、ipTM 和排序，请使用独立的输出目录，在有标签的数据上比较召回率后再决定是否用于初筛。不同步数的预测不会相互复用。

托管环境中的 SimpleFold2 在单模型和混合模型任务中都能复用预测进程。每对结果单独校验、保存。中断后用原命令和同一目录继续即可。显存紧张时按阶段调入权重，详见 [SimpleFold2 显存管理](doc/simplefold2_cuda.md)。

`run`、`infer`、`screen`、`bench pairs`、`bench structure` 和 `doctor` 统一使用 `--sf-version`。每条命令选择一个 SimpleFold2 版本，切换版本请换结果目录。`prediction.json`、`screen.tsv`、`screen_metrics.json` 和基准明细中的 `checkpoint` 记录实际版本。普通预测在 `infer/simplefold2/` 中保存结构、PAE 和置信度，修改评分阈值后可直接用 `score` 重算。

默认 3B、置信模型和两个语言模型的公开权重共约 54 GB，此外还需要安装依赖的空间。`--weights-dir` 可统一指定权重目录。首次运行时，StructPPI 用随包安装的 uv 准备隔离的 Python 3.12 环境。编译器可用时自动构建和缓存原生 CUDA 库，编译条件不满足时使用 CUDA Graph 采样。详细范围、特征复用和计时方法见 [SimpleFold2 CUDA 验证](doc/simplefold2_cuda.md)。

在单张 RTX 5090 上，两对短链的 3B 初筛耗时中位数从 40.74 秒降到 28.33 秒。两条路径得到相同的排名，但有一对的 ipTM 从 0.514 降到 0.481。使用固定分数阈值时，建议先在带标签数据上复核入围结果。

## 链间接触图

`screen --contacts` 默认用 **Protenix Mini** 和 **ESMFold2.1-Fast** 分别计算每个有序序列对。两个模型都在距离分布头之后结束推理，跳过扩散采样、坐标生成和结构置信度计算。默认只用序列，不提交 MSA 搜索。

```bash
# 两个模型各输出一张图
structppi screen --contacts -i pairs.tsv -o results/contacts

# 只用 ESMFold2.1-Fast
structppi screen --contacts --model ef2.1-fast -i pairs.tsv -o results/fast

# 只用 Protenix Mini，并且只读本地比对
structppi screen --contacts --model ptxm -i pairs.tsv \
  --msa-dir alignments --msa-offline -o results/mini
```

**查看结果**　用浏览器打开结果目录的 `contacts.html`，选择配对。移动指针或输入从 1 开始的残基编号，就能在相同位置对照两种模型的数值。小批量的矩阵随页面保存。大批量时，按页面提示选择该结果目录下的 `contacts/` 子目录，浏览器在本地按需读取并校验文件。

**读取矩阵**　`screen.tsv` 按输入顺序列出配对、模型、种子、链长和相对于结果目录的 `contact_map` 路径。重复序列沿用 `canonical_pair` 的文件。每个 `contacts.npy` 都是形状为 `(query_length, target_length)` 的 `float32` 矩阵，行对应 query，列对应 target。下例读取第一张成功的图。

```python
import csv
from pathlib import Path
import numpy as np

root = Path("results/contacts")
with (root / "screen.tsv").open(encoding="utf-8", newline="") as stream:
    row = next(r for r in csv.DictReader(stream, delimiter="\t") if r["status"] == "predicted")
contacts = np.load(root / row["contact_map"], allow_pickle=False)
print(row["model"], contacts.shape, contacts[0, 0])  # 两条链各自第 1 个残基
```

两种模型都按各自的距离分箱汇总 8 Å 内的接触概率。数值描述一对残基的预测接触情况，不能直接当作蛋白互作概率。程序分别保存两张图，不合并分数，也不做 ipTM 排名。需要 `--top-k`、复筛或 `bench screen` 时请用下面的排名模式，并使用另一个结果目录。

首次运行会在受管环境中单独编译并缓存支持接触图的 CUDA 后端，需要 NVIDIA GPU、Git、Bash、G++ 和兼容的 CUDA Toolkit。缺少源码、工具链或权重时可能触发下载。编译失败会报错，不会改跑结构预测。每个任务使用一张 GPU，可用 `--devices 0,1` 并行。默认种子分别为 42 和 0，指定 `--seed` 会同时覆盖两者。提供 `--msa-dir` 或显式启用 `--msa` 时，只有 Protenix Mini 使用比对。未加 `--msa-offline` 时可能向配置的服务提交缺失序列。

## 初筛与复筛

不加 `--contacts` 时，`screen` 按表中指定的配对计算，用一个模型的 ipTM 排名。为减少初筛耗时，默认选择 SimpleFold2，每个候选只保留结构和排名所需的置信度结果，省去完整 PAE 的导出。用 `--model` 可以选择下表中的任意模型。需要为全部候选计算界面分数时，直接用 `run`。

```bash
# 默认用 SimpleFold2 初筛，取前 10 对交给 AF2M
structppi screen -i pairs.tsv -o results/screen \
  --top-k 10 --refine-model af2m

# 用 Fast 初筛，只有入围的配对才为 ESMFold2.1 复筛准备 MSA
structppi screen -i pairs.tsv -o results/ef21-screen \
  --model esmfold2.1-fast --top-k 10 --refine-model esmfold2.1

# 用 Boltz-2 初筛，再用 SimpleFold2 复筛，两个阶段都只用序列
structppi screen -i pairs.tsv -o results/reverse \
  --model boltz-2 --top-k 10 --refine-model simplefold2 --refine-seed 11 22 --no-msa
```

使用 MSA 的初筛模型会先按序列去重，为每条链准备 A3M。任一条链缺少比对且无法补齐时，初筛会报错。复筛时，需要 MSA 的模型优先复用初筛的比对。用 Fast 初筛时，程序会等排名完成后再为需要比对的复筛模型准备入围序列的 A3M。传入 `--no-msa` 可让两个阶段都只用序列。续跑旧的单序列任务时也要加上 `--no-msa`，切换到 MSA 模式请换一个结果目录。

`screen.tsv` 记录初筛模型、种子、ipTM、排名、结构路径和失败原因。`--top-k` 将入围配对的双链 FASTA 写入 `selected/`。可用 `--refine-model af2m boltz-2` 同时指定多个复筛模型，或用 `--refine-model all` 选择全部模型。结果沿用 `selected/<pair>/af/`，明细见 `pair_tasks.tsv`。`--seed` 指定初筛种子，`--refine-seed` 指定复筛种子。旧选项 `--af-model` 和 `--af-seed` 仍可用。

同一有序序列对只占一个名额。别名行的 `inference` 为 `alias` 且 `selected=0`。只有全部独立候选评分成功才启动复筛。`screen_metrics.json` 中的 `screen_complete` 表示排名完整，`complete` 表示所有请求的阶段都已完成。

失败后用原命令重跑同一目录即可恢复。SimpleFold2 的初筛重试保存在 `simplefold2/retry_*/`，其他模型从 `ranking/` 复用校验通过的标准预测。若目录缺少 `pair_plan.json`，或改变了输入顺序、初筛模型、采样器、种子、比对内容或导出名额，请使用新目录。只想比较不同 K 时可使用下方的离线评估。

### 离线评估初筛

`bench screen` 只读取已有结果，无需启动模型。可以用全量预测作对照，或提供独立标注，也可同时提供两者。对照目录应由同一份配对表的批量 `run` 生成，覆盖所有独立候选。比较成本前，请确保两个目录使用同样的下游模型和种子。

```bash
structppi bench screen -i results/screen --baseline results/direct -o evaluation.json
structppi bench screen -i results/screen --labels pairs.tsv --top-k 5
```

- `--labels` 可直接复用 [`bench pairs` 的三列输入](#带标签的蛋白对)。前两列使用初筛表中的序列。评估旧结果时还可通过 `--fasta proteins.fa` 映射标注表里的 ID。输入顺序可以变化，仍按有方向的序列对匹配。相同配对的别名和重复行只计一次，标签冲突会报错。
- 同时兼容带表头的两列 TSV（`pair`、`label`），每个 `canonical_pair` 恰好一行。两种格式都要求阳性为 1，阴性为 0，覆盖所有候选，包括落选者。无阳性时召回率为 `null`。报告给出入围阳性数、漏选数、Recall@K 和 Precision@K。
- `top_k_overlap` 为各模型按种子间 ipSAE 中位数排序后，与初筛前 K 名的重合比例。同分按 pair ID 排序。旧字段 `af_top_k_overlap` 保留相同的值。只有独立的实验标注才能支持对真实相互作用召回率的判断。
- 两边都完成计算，且模型参数、种子、入围项的 MSA 与后端记录匹配时，报告可给出墙钟加速比和节省的 GPU 小时。任何一侧复用了预测或离线指定的 K 与实际复筛数量不同，就不计算加速比。请使用相同硬件和缓存条件，区分冷启动与稳态。`allocated_gpu_hours` 按各阶段的设备预算乘以墙钟时间估算，包含等待时间。

## 单机多 GPU 推理

`infer`、`run`、`bench` 和 `screen` 接受 `--devices`。编号从当前作业可见设备的 0 开始。例如作业环境设置 `CUDA_VISIBLE_DEVICES=5,3` 时，`--devices 0,1` 分别分派到卡 5 和卡 3。省略此参数沿用原来的单卡执行方式。

```bash
# 两张卡分担模型和种子，已有的单卡结果可继续复用
structppi run -i pairs.tsv -o results/pair \
  --model af2m boltz-2 --seed 11 22 33 44 --devices 0,1

# 四张卡分担参考复合物，MSA 就绪后即可开始推理
structppi bench structure -i references/ -o results/bench --model esmfold2 --devices 0,1,2,3

# 每卡一个 SimpleFold2 副本，按 ipTM 排序后用两个模型复筛前 20 对
structppi screen -i pairs.tsv -o results/screen4 \
  --devices 0,1,2,3 --top-k 20 --refine-model af2m boltz-2
```

默认每个预测使用一张卡。所有模型在默认后端下都按**每卡一个常驻进程、一次一个复合物**运行。相同模型连续接收已就绪的任务，包括后续才完成 MSA 的输入。即使设置 `--batch-size 1`，也会复用进程。换模型前先退出旧进程，推理队列清空后释放显存，CPU 可继续评分。全部命中缓存时无需启动推理进程。

批量 `run`、`bench pairs`、`bench structure` 和 `screen` 的所有模型默认**按输入总长度从短到长推理**。总长度是实际送入模型的各条链的残基数之和，重复链按拷贝数计入，启用裁剪时按裁剪后的长度计算。每次派发只比较当前已就绪的复合物，等长时保留入队顺序。后续完成 MSA 的输入参加下一次排队，已派发的批次继续执行。

多卡并行时，每张卡在分到的批次内从短到长处理，完成顺序可能不同。`run`、`bench` 和 `screen --contacts` 的汇总表按输入顺序写入，普通 `screen` 按 ipTM 排名。

AF2、AF2M、Boltz-2、OpenDDE-v2、Mol-1、Protenix 系列和 ESMFold2 使用 LocalFold 的 `--serve` 接口。GPU 推理时，CPU 可准备下一份输入并校验上一份输出。SimpleFold2 由托管 Python 进程逐对预测，按可用显存安排权重。常驻期间各模型仍需为当前输入分配临时显存，长序列可能超出单卡容量。

若单个长复合物需要跨卡，可给 Boltz-2、Mol-1 或 ESMFold2 指定 `--devices 0,1 --gpus-per-fold 2`。四张卡加 `--gpus-per-fold 2` 会形成两个互不重叠的双卡组。每个跨卡预测单独调用支持 `--gpus=N` 的原生后端。分片宽度写入预测元数据，比较不同宽度时请使用不同结果目录。

SimpleFold2 在多卡上并行处理不同复合物或种子，每个预测使用一张卡。在 `screen` 中，`--gpus-per-fold` 仅作用于支持跨卡的复筛模型。SimpleFold2 初筛按双链总长度的平方均衡分片，每个副本只加载一次 predictor。多分片的查询、日志及 Apple 元数据在 `simplefold2/shard_*/`。程序按估算的主机可用内存限制副本数，也可用 `--sf-workers N`（别名 `--screen-workers`）设置上限。用 `--msa-cpu` 控制比对并发。复筛分别用 `--devices` 和 `--score-workers` 控制推理和评分的并发，评分并发上限与 GPU 工作进程数相互独立。

可选的 `--gpu-profile /data/structppi/gpu-history.jsonl` 在标准预测队列中记录卡组、长度和 MSA 深度区间、模型参数、批次墙钟时间和显存样本。后续运行使用同一文件，可按历史耗时和可用显存选择卡组。显存由 `nvidia-smi` 对后端进程和子进程抽样，短时峰值可能漏采。SimpleFold2 初筛的耗时及显存可查 Apple 的 `run_metadata.json`。[调度设计与性能验收](doc/multi_gpu_inference.md)

## 模型与参数

运行 `structppi models`（源码目录中用 `python main.py models`）可在终端查看模型、默认版本和 MSA 支持情况。表中的名称和短别名都可传给 `--model`。此命令直接读取项目配置，无需 GPU 或下载权重。

`run`、`infer`、`bench pairs`、`bench structure` 和 `doctor` 支持在一次调用中选择多个模型。例如 `--model af2m simplefold2` 与旧写法 `--model af2m --model simplefold2` 等效。模型按首次出现的顺序去重，`--model all` 选择下表全部模型。`screen` 的 ipTM 初筛阶段只选一个模型。

| 模型参数 | 检查点 | CUDA 后端 | 默认种子 | 其他默认参数 |
| --- | --- | --- | ---: | --- |
| `af2` | `model_1_ptm`（AlphaFold2 Monomer pTM，INT5） | `cf-af2` | 0 | 3 次 recycle，最多 512 个 MSA 聚类中心、1024 条额外序列 |
| `af2m` | `model_1_multimer_v3`（AlphaFold-Multimer v3，INT5） | `cf-af2` | 0 | 3 次 recycle，最多 512 个 MSA 聚类中心、1024 条额外序列 |
| `boltz-2` | `boltz2` | `cf-af3` | 42 | 3 次 recycle，200 个扩散步，每个种子 1 个样本 |
| `opendde-v2` | `opendde_v2` | `cf-af3` | 42 | 3 次 recycle，200 个扩散步，每个种子 1 个样本 |
| `mol-1` | `mol1` | `cf-af3` | 42 | 3 次 recycle，200 个扩散步，每个种子 1 个样本 |
| `protenix-v2` / `ptx` | `protenix2` | `cf-af3` | 42 | 主干运行 10 遍，200 个扩散步，每个种子 5 个样本 |
| `protenix-mini` / `ptxm` | `protenix_mini` | `cf-af3` | 42 | 主干运行 4 遍，5 个扩散步，每个种子 5 个样本 |
| `esmfold2` | `ef2` | `cf-ef2` | 0 | 默认使用 MSA，主干运行 4 遍，调度 200 步 |
| `esmfold2.1` | `ef2.1` | `cf-ef2` | 0 | 默认使用 MSA，主干运行 4 遍，调度 200 步 |
| `esmfold2-fast` | `ef2-fast` | `cf-ef2` | 0 | 仅序列，主干运行 4 遍，调度 200 步 |
| `esmfold2.1-fast` | `ef2.1-fast` | `cf-ef2` | 0 | 仅序列，主干运行 4 遍，调度 200 步 |
| [`simplefold2`](#simplefold2-模型) | `simplefold2_3b` | 自动选择 | 42 | 默认 3B，开启置信模型 |

模型版本、权重来源和默认推理参数集中在 `scripts/config.py` 的 `MODELS` 中。每个模型使用各自上游发布的权重和许可。[项目配置](scripts/config.py) · [上游权重说明](https://github.com/sokrypton/colabfold-cuda#weights-and-their-terms) · [AlphaFold 参数许可](https://github.com/google-deepmind/alphafold#model-parameters)

### AF2 与 AF2M

两者共用 `cf-af2` 可执行文件，分别加载 `model/` 和 `model-multimer/` 下的权重。`af2` 的“单体”指训练所用的权重类型。在蛋白对任务中仍输入两条链，输出双链结构和界面评分。两个模型都支持 MSA 和 `--no-msa`，仅用于结构预测模式。

同一次运行中可用 `--model af2 af2m` 比较两套权重。预测分别写入 `infer/af2/` 和 `infer/af2m/`，表格分别使用 `af2_iptm` 和 `af2m_iptm` 等列。旧记录中的 `model_1_multimer_v3` 属于 AF2M。若原目录的模型名和检查点不一致，请为新任务选择独立输出目录，以免混用结果。

### Protenix 模型

`ptx`、`ptx2` 和 `ptx2.0` 都选择 Protenix-v2。`ptxm` 选择支持 MSA 的 Protenix Mini v0.5.0 默认版。两者默认复用本地 MSA，支持 `--no-msa`。单卡推理使用原生 `cf-af3 --serve`，同一模型连续处理不同复合物和种子。每个种子分别从 5 个样本中选出排名最高的结构用于评分。

在新机器上，若已有的 `cf-af3` 缺少 Mini 支持，先运行以下命令。构建需要 Git、C++17 编译器和 CUDA 工具链。项目会在受管环境中单独编译支持 Mini 的 `cf-af3` 和配套特征处理程序，保留已安装的 LocalFold。显式指定的 `--cuda-dir` 或 `COLABFOLD_CUDA_DIR` 优先，需要指向支持所选模型的构建。

```bash
structppi doctor create --model ptx ptxm
structppi doctor --model ptx ptxm
structppi bench pairs -i pairs.tsv --model ptx ptxm -o results/protenix
```

首次推理从 [af3-any-model](https://huggingface.co/sokrypton/af3-any-model/tree/main/protenix) 下载两个独立的 INT8 权重包，默认放在 `~/weights/structppi/` 下。原生后端无需 PyTorch `.pt` 文件。量化、采样和浮点运算会影响数值，结果可能与官方 PyTorch 推理有差异。

### ESMFold2 模型

四个版本共用 ESM-C 6B，每个版本使用独立的结构权重、输出目录和预测缓存。原有的 `--model esmfold2` 仍选择标准版 ESMFold2。Biohub 的 [ESMFold2.1 和 ESMFold2.1-Fast](https://huggingface.co/biohub/ESMFold2.1-Fast) 更新了置信度预测头，以改善无序区的 pLDDT 高估。命令行也接受表中的短名称，例如 `ef2.1-fast`。

```bash
# 仅用序列预测，自动跳过 MSA 搜索
structppi run -i pairs.tsv --model esmfold2.1-fast -o results/ef21-fast

# 比较四个版本，两个标准版共享比对
structppi bench pairs -i pairs.tsv --model esmfold2 esmfold2.1 esmfold2-fast esmfold2.1-fast -o results/ef2
```

Fast 模型不接收 A3M。单独选择 Fast 并显式要求 `--msa` 时会报错。另行指定 `--crop` 时，裁剪步骤仍需要 MSA，Fast 模型只接收裁剪后的序列。给标准版传 `--no-msa` 只会关闭比对输入，模型权重保持不变。

程序随 LocalFold 安装，自动完成嵌入和结构预测。多卡运行可以用 `--devices` 分配不同预测，或用 `--gpus-per-fold` 指定单个预测使用的 GPU 数量。

当前 `cf-ef2` 的[噪声调度](https://github.com/sokrypton/colabfold-cuda/blob/d136a12e8f5b71f02815318601f29fe069fb5177/ef2/src/sampler.cuh#L41-L54)会移除高于检查点上限的噪声级，并从上限开始采样。因此日志中的 `Parameters` 记录 200 步，`sampler` 记录实际执行的 134 步。比较后端速度时请使用后者计算每步耗时。

单卡预测使用常驻的 `cf-ef2 --serve` 进程。显式选择 `--backend python` 时，每个版本使用对应的 Biohub 仓库。用 `--esm-model` 或 `ESMFOLD2_MODEL` 指定自定义权重时，一次只能选择一个 ESMFold2 版本。

较长的输入可能触发 ESMFold2 后端的分片计算。如果已经处理过其他样本的进程报出分片三角乘法不支持 FP8，程序会先用新进程按原精度重试一次。只有新进程也出现该错误时，程序才会用 `--no-fp8` 重试，并让同一张卡后续达到该长度的输入也关闭 FP8。较短输入仍用默认精度。关闭 FP8 可能影响数值结果，记录在 `prediction.json` 的 `execution.no_fp8` 中。真正的显存分配失败会单独报告，其他待算项仍会继续。

### 推理默认值和随机种子

要比较 AF2M 和 Boltz-2 在不同种子下的结果，可以让两个模型分别使用种子 11、22 和 33。这样共用同一份 MSA，为同一对链生成 **6 份预测**。

```bash
structppi run -i pairs.tsv \
  --model af2m boltz-2 --seed 11 22 33 \
  -o results/replicates
```

显式指定种子时，每份结构写入独立目录，例如 `infer/af2m_seed-11/fold.cif`。省略 `--seed` 时，每个模型使用默认值，目录名只含模型名，如 `infer/af2m/`。`infer` 也接受相同的 `--seed` 写法。AF2 和 AF2M 的种子控制 MSA 抽样，在比对较浅时，不同种子可能产生相同结构。

**补跑一个种子**时，在同一条命令中将列表改为 `--seed 11 22 33 44`。输入、A3M、后端、权重目录和推理参数匹配时，已有六份预测会被复用，只需为两个模型各补跑一次。每份预测的模型和种子都保存在 `score/scores.csv` 中。

### 控制批量推理和并发评分

| 参数 | 适用命令 | 默认值与作用 |
| --- | --- | --- |
| `--seed-batch-size N` | `run`、`infer`、`screen` 复筛、`bench` | 每个模型每次最多合并 8 个待计算的种子。设为 1 可逐种子运行。 |
| `--score-workers N` | `run`、`score`、`bench` | 默认同时处理最多 4 个评分任务。`bench` 按参考文件或蛋白对并发。长序列或可用内存较少时可以先设为 1。 |
| `--batch-size N` | 批量 `run`、`screen` 复筛、`bench` | 多卡调度时每次最多分配给一个卡组的复合物数，默认 16。独立启动的后端也用它限制原生批次大小。 |

连续多批都要运行多个模型时，每张卡优先处理上一批留在显存中的模型，其余模型按请求顺序运行。例如两批都指定 `--model af2m boltz-2`，第一批先计算 AF2M，第二批先计算 Boltz-2。这样可以少加载一次权重。模型内部仍按就绪输入的总长度升序处理，同一输入的种子顺序和报告行序保持不变。见[单卡实测与验收方法](doc/multi_gpu_inference.md#单卡实测)。

调度器先跳过已完成且校验通过的预测。常驻进程逐个处理复合物。同一复合物的多个种子按后端能力处理，`--seed-batch-size 1` 可逐种子提交。AF2 和 AF2M 按种子准备 MSA 特征，ESMFold2 逐个接收种子。Boltz-2、OpenDDE-v2 和 Mol-1 可共享输入特征并按种子分别保存样本。SimpleFold2 接收同一复合物的种子列表。每个种子的目录、参数和报告格式保持不变。

单个预测跨卡、缺少配套特征工具、显式指定 SimpleFold2 外部解释器，或主机内存限制了可保留的 SimpleFold2 副本数时，标准队列沿用独立调用方式。日志中的 `Started resident` 记录进程号，报告的 `inference` 列用 `resident` 标记常驻预测，`reused` 表示复用已有结果。

ipSAE 由进程内的线程池处理，多个样本共用已加载的评分代码。每份报告独立写入临时目录，校验后再发布。DockQ 仍采用独立子进程，默认将 `OPENBLAS_NUM_THREADS`、`MKL_NUM_THREADS` 和 `OMP_NUM_THREADS` 设为 1。已设置的环境变量优先，推理后端的线程设置保持不变。

## 结果与日志

在终端运行 `run`、`infer`、`bench pairs` 或 `bench structure` 时，`tqdm` 进度条会显示已处理任务数、总数、耗时、速度和预计剩余时间。每个输入、模型与随机种子的组合算一个任务。重复的蛋白对只计一次，多张 GPU 共用一条进度条。`screen` 的初筛和复筛分别显示 `Screen` 和 `Refine`。

缓存命中和失败都计入已处理数，分别标为 `reused` 和 `failed`。SimpleFold2 在每个候选的本批种子全部完成后更新进度，部分模型会在整批返回后一起更新。进度达到 100% 时，结果校验或后台评分可能仍在进行，请以命令最终状态和结果表为准。

进度条写入标准错误，重定向到文件时默认关闭。设置 `STRUCTPPI_PROGRESS=1` 可强制显示，设置 `STRUCTPPI_PROGRESS=0` 可关闭。直接运行 `infer -o DIR` 时，若终端正在显示进度条，底层程序的详细输出写入 `DIR/infer.log`，显式指定 GPU 时沿用分卡日志。

快速开始中的 AF2M 预测会生成以下文件。

```text
results/pair-ab/
├── inputs.json
├── summary.tsv
├── tasks.tsv
├── msa.log
├── infer.log
├── score.log
├── msa/
│   ├── hash_dir_map.tsv
│   └── …/0.a3m
├── infer/af2m/
│   ├── fold.cif
│   ├── fold.pdb
│   ├── fold_confidences.json
│   ├── fold_summary_confidences.json
│   └── prediction.json
└── score/
    ├── scores.csv
    └── af2m/
```

| 想查看什么 | 打开哪个文件 |
| --- | --- |
| 本次计划完成了几项，代表结构在哪里 | `summary.tsv` 按输入对汇总，包含计划数、完成数、失败数、失败原因，以及各模型的 ipSAE 中位数、范围、有效种子数和结构相对路径。 |
| 哪个模型或种子失败，重跑时有没有使用缓存 | `tasks.tsv` 每个模型和种子一行，给出阶段、状态、原因、推理耗时、评分阈值和结构路径。`inference` 列取值为 `computed` 或 `reused`。 |
| 两条链的 MSA 是否复用、由哪个服务生成 | `msa.log` |
| 某次推理实际用的检查点、种子及参数 | `infer.log`。用脚本读取时，查看对应 `prediction.json` 的 `checkpoint` 和 `parameters` 字段。 |
| 预测结构、逐残基或逐原子的置信度 | `fold.cif` 和 `fold_confidences.json`。后者包含 PAE 和模型提供的 pLDDT。 |
| 不同模型和种子的界面评分 | `score/scores.csv` 每份预测一行。对应的评分子目录保存链对报告、逐残基报告和 PyMOL 脚本。 |

**代表结构如何选择。** 每个模型单独汇总成功评分的种子，选择 ipSAE 最接近该模型中位数的结构。多个种子并列时取较小的种子编号。例如 `af2m.n` 为有效种子数，`af2m.seed` 和 `af2m.structure` 指向代表预测。没有有效评分时，对应结构栏留空。

两张顶层表反映最近一次 `run` 明确请求的模型和种子，运行时逐阶段刷新。要追加重复并查看完整摘要，在原命令中写上已有和新增的种子。结构、参数和比对匹配的任务会复用。单独运行 `score --result-dir` 会按新的阈值更新该计划的摘要，`score/scores.csv` 仍列出目录中所有可评分的历史预测。

三个日志均在结果目录顶层，按 PLINK 风格记录生效选项、起止时间、耗时、状态和退出码。同目录重跑时追加日志。遇到 `SKIPPED`，先查前一步的日志。如果只是一部分预测失败，`run` 会为成功的预测打分，并返回非零退出码。解决报错后，以相同命令和目录重跑即可。[PLINK 日志说明](https://www.cog-genomics.org/plink/2.0/general_usage)

常驻推理的 `infer_seconds` 可包含输入准备、等待前一份请求结束和输出校验。不同任务的计时可能重叠。`run` 的 `score.log` 记录推理期间已提交的评分数，耗时只覆盖推理结束后的等待和汇总。比较整轮耗时可用 `time structppi run ...`，请勿累加各行的时间。

### 结果校验和历史重算

发布前会检查蛋白链、坐标、PAE 矩阵、残基顺序、pLDDT 和置信度。受管预测保存输出的 SHA-256 及权重文件标识。匹配的旧预测首次复用时补做校验。若受管预测参数一致但输出损坏或检测到权重变化，原目录保存在 `infer/.colabfold-invalid-*`，只重算受影响的任务。输入或推理参数冲突仍会拒绝覆盖。

0.8.0 修正了链顺序可能影响 ipSAE 汇总值的问题。对于已有结果，执行 `structppi score --result-dir results/pair-ab` 可用新评分器重新评分，无需重新预测。批量结果请指定单对目录。`run` 的退出码只反映本次请求，历史错误保留在日志和 CSV 中。独立 `score` 仍检查所有历史任务。

## 分步运行

需要单独准备 MSA、更换模型或重算评分时，可以分别运行三个阶段。以下三条命令与快速开始中的 `run` 使用相同的输入和目录。

```bash
structppi msa -i pairs.tsv --result-dir results/pair-ab
structppi infer -i pairs.tsv --model af2m --result-dir results/pair-ab
structppi score --result-dir results/pair-ab
```

**准备多条序列的 MSA。** `msa -i` 可直接读取配对 TSV，也可读取单链 FASTA、CSV 或目录。目录仅读取一级目录下的 `.fa`、`.faa`、`.fasta` 和 `.csv`，CSV 的序列列名为 `sequence` 或 `seq`。程序按序列内容去重，同一条序列只需生成一份比对。多行输入时，`infer` 输出 `pair_tasks.tsv` 和 `pairs/<pair>/infer/`，只做结构预测。

**跨结果目录复用 MSA。** 假设 `inputs/` 中包含 `query.fa` 和 `target.fa`，可以先为整个目录准备比对，再为其中一对链运行推理。

```bash
structppi msa -i inputs/ --result-dir results/shared
structppi run -i pairs.tsv --model af2m \
  --msa-dir results/shared/msa --result-dir results/new-pair
```

`msa`、`run`、`bench pairs`、`bench structure` 和 `screen` 优先使用结果目录的比对，再从 `--msa-dir` 指定的共享目录复制缺项。程序会校验 `0.a3m` 的首条序列，索引缺失或过期时仍可按内容查找。各模型和种子共享同一份比对。新生成的比对只写入本次输出目录，共享目录保持只读。启用裁剪时，裁剪和推理使用同一份本地比对。

**合并已有 MSA 目录。** 用 `msa add` 将多次运行的比对复制到一个独立的共享目录。合并过程完全离线，源目录保持不变。

```bash
structppi msa add --msa-dir results/a/msa results/b/msa --msa-out results/merged-msa
structppi run -i pairs.tsv --msa-dir results/merged-msa --msa-offline -o results/new
```

`--msa-dir` 可用空格或逗号分隔，也可重复指定，例如 `--msa-dir msa1,msa2 --msa-dir msa3`。`--msa-out`（简写 `-o`）须指向与输入相互独立的新目录或空目录。默认按序列 MD5 分两层存放，`--depth 0` 可关闭分片。

程序递归查找 `0.a3m`，忽略临时工作目录，按首条序列去重（忽略大小写），并重建 `hash_dir_map.tsv`。同一序列保留输入顺序中最先遇到的完整比对，目录内按路径排序，不拼接同源序列。首条序列缺失或无效的文件会列出并跳过。所有输入均无有效比对时，命令报错退出。

**只使用本地比对时请加 `--msa-offline`。** 单独指定 `--msa-dir` 仍允许向 MSA 服务请求缺少的比对。`--msa-offline` 下缺少比对会报告失败，不会自动改成单序列推理。该选项仅限制 MSA 请求，首次运行时模型和依赖仍可能需要下载。

独立的 `infer` 不发起 MSA 搜索。启用 MSA 的模型要求两条链都有匹配的 A3M，Fast 模型可直接读取序列。使用 `--result-dir DIR` 或 `-o DIR` 时，默认从 `DIR/msa` 读取比对。如果 `-o` 指向名为 `infer` 的子目录，则读取与它同级的 `msa` 目录。可用 `--msa-dir` 指定其他缓存。只用序列时可运行 `structppi infer -i pairs.tsv --model af2m --no-msa -o results/sequence-only/infer`。

**调整评分阈值。** 在已有结果目录运行 `structppi score --result-dir results/pair-ab --pae-cutoff 8 --dist-cutoff 10` 即可重新打分。两项阈值的默认值均为 10 Å。`scores.csv` 汇总本次评分，详细报告按阈值分别保存。已有 Boltz 或兼容布局的预测可用 `structppi ipsae -i /path/to/predictions -o results/scores.csv` 评分。

也可直接对外部预测目录使用 `structppi score -i boltz_results/ -o results.csv`。

### 导出外部程序的输入

`export` 只读取已有 A3M 并写出外部模型的输入。可以使用两个 FASTA 的全组合，也可以提供两列配对表或带 0/1 标签的三列表。使用 ID 时加 `--fasta` 指定 FASTA 文件或目录，直接输入序列时可省略。标签不会写入模型输入。

```bash
structppi export -i pairs.tsv --msa-dir results/shared/msa \
  --format proteinx -o inputs.json
structppi export -i pairs.tsv --msa-dir results/shared/msa \
  --format boltz -o boltz_inputs/
```

默认的 `proteinx` 生成一个 JSON 文件，`boltz` 为每个配对生成一份 FASTA。两种格式都引用现有比对的绝对路径，移动缓存后需重新导出。若有链缺少比对，命令会在写入前报错，可用 `msa` 补齐后重试。

### 可选的无序末端裁剪

默认使用两条全长序列运行 `msa → infer → score`。要研究去掉预测无序末端后的复合物，在 `run`、`bench pairs` 或 `infer` 中加入 `--crop`（兼容 `--trim-disorder`）。首次使用 `--crop` 或 `trim` 时，StructPPI 自动准备缺少的 DISOPRED3、参考库 `dso_lib` 和 PSI-BLAST，后续直接复用。

```bash
structppi run -i pairs.tsv --model af2m \
  --crop -o results/pair-ab-trimmed
```

裁剪在 MSA 完成后、推理开始前运行。缓存的 A3M 提供每个位置的进化信息。流程从比对中提取与查询残基对应的列，用 `psiblast -in_msa` 计算位置特异性评分矩阵（PSSM），再调用 DISOPRED3 的三个分类器和组合模型。默认取前 1024 条不同的有效对齐行（含查询）构建 profile，结构推理使用按保留区间裁剪的完整 A3M。这样可以省去本地 UniRef 数据库和第二次同源搜索。上游示例推荐 UniRef90，使用其他来源的比对可能改变预测边界。[DISOPRED3](https://github.com/psipred/disopred) · [上游 BLAST+ 流程](https://github.com/psipred/disopred/blob/d4eb64cd16500d09c3743e16b637feac1be8f8e3/BLAST%2B/run_disopred_plus.pl) · [NCBI 对外部 MSA 的说明](https://www.ncbi.nlm.nih.gov/books/NBK569852/)

裁剪使用 DISOPRED3 逐残基给出的无序标记 `*`，从 N 端和 C 端移除连续的无序区。这里预测的是固有无序。内部无序区保留，以维持链的连续性。无序区也可能参与结合，可以把全长预测和裁剪预测放在两个结果目录中比较。缓存只有查询序列、整条链都被判为无序或预测器失败时，这次裁剪会报错并停止后续推理。

批量 `run`、`infer` 和 `bench pairs` 按单链裁剪，再按配对推理。每条链的 A3M 就绪后即可排队。序列和 A3M 内容都相同的链只计算一次，即使它在不同配对中分别作为查询链和目标链。续跑时会先校验已有配对的输入、工具和输出文件，校验通过的链也能供其他配对复用。每个配对仍保留独立的裁剪文件。

批量裁剪按当前进程可用的 CPU 和容器配额自动并发，默认最多 16 条链。显式指定 `--msa-cpu N` 可覆盖。MSA 搜索默认并发仍为 4，公共 ColabFold 最多使用一个名额。两条链都就绪的配对即可进入推理队列。

每条链完成后，程序立即将无序预测和裁剪后的 A3M 压缩保存到 `$XDG_CACHE_HOME/structppi/crop`（默认 `~/.cache/structppi/crop`）。不同模型、输出目录及 `trim` 共用此缓存。缓存按原序列、全长 A3M 内容、裁剪参数和工具版本区分。命中前校验文件，损坏时重新计算。可用 `STRUCTPPI_CROP_CACHE` 指定目录，设为 `off` 可关闭跨任务缓存。缓存含序列信息，可在任务结束后清理。

例如，输入为 A–B、A–C 和 B–C 时，只需裁剪 A、B、C 各一次。若 A 和 C 先完成，A–C 可以先推理。启用 MSA 的模型接收两条裁剪后的序列及对应的 A3M。单序列模式只接收裁剪后的序列。

| 输出 | 内容 |
| --- | --- |
| `trim.log` | 记录各链的 profile 行数、保留区间、单链计算时间或复用状态。批量模式中，末尾的 `Elapsed time` 只统计配对处理阶段，单链裁剪可能已提前完成。 |
| `trim/query/`、`trim/target/` | `disorder.diso` 给出全长序列每个残基的预测。`trimmed.fa` 和 `0.a3m` 是实际用于推理的链和比对。 |
| `trim/trim.json` | 原始序列与 A3M 的摘要，各链的原始长度及从 1 开始、两端均包含的 `start`、`end`。裁剪后第 `i` 个残基对应原序列第 `start + i - 1` 个。 |
| `infer/<模型目录>/prediction.json` | `trim.original_residues` 记录这份结构对应的原始区间。评分针对实际送入推理的残基。 |

### 先裁剪一遍，供多个模型使用

一次性运行可以直接给 `run` 或 `bench pairs` 加 `--crop`。要在不同模型间共享输入表，用已有全长比对单独执行一次 `trim`。输出目录需要是新目录或空目录。后续运行直接读取裁剪后的表，省略 `--crop`。

```bash
structppi trim -i pairs.tsv --msa-dir msa_db -o cropped
structppi bench pairs -i cropped/pairs.tsv --model esmfold2.1 --no-msa -o results/ef2
structppi run -i cropped/pairs.tsv --model af2m --msa-dir cropped/msa_db --msa-offline -o results/af2
```

- `pairs.tsv` 保留裁剪成功的配对、原行序、重复行和可选标签。坐标从裁剪后的第一位开始。
- `msa_db/` 按裁剪后序列建立索引。多个原序列裁成相同序列却有不同 A3M 时，按输入顺序保留第一份，并在 `mapping.tsv` 的 `msa_conflict` 列标明受影响的链。
- `mapping.tsv` 记录每一行的原序列、标签、输入和输出行号、两条链在原序列上的闭区间、状态及失败原因。行号从 1 开始，不计表头。部分失败时保留成功结果，进程返回 1，失败行没有输出行号。

<details>
<summary>检查裁剪组件、提前下载和复用已有安装</summary>

两种 `doctor` 检查都会报告 `Crop (--crop)` 的本地状态。缺少可选组件时会提示首次使用时安装，已有安装异常时会显示警告。两种检查都不会下载裁剪组件，也不会影响全长预测。

在联网机器上创建受管环境时，可用 `structppi doctor create --with-crop` 同时准备裁剪组件。显式要求安装而准备失败时，命令会返回非零状态。离线使用前请先备好所需的工具、权重和比对。`--msa-offline` 只限制比对检索。

- 缓存默认位于 `~/.local/share/structppi-tools/tools/crop/`。首次安装用 `curl` 从上游下载并核对 SHA-256。Linux x86_64 使用预编译程序，Linux aarch64 需要 `make`、`gcc` 和 `g++` 编译 DISOPRED3。
- 已有安装可用 `DISOPRED_HOME` 指向含 `bin/` 和 `data/` 的根目录。`DSO_LIB_PATH` 可指定参考库，默认先查找安装目录中的 `dso_lib/`。系统 `PATH` 中的 `psiblast` 会优先使用。
- 适配器支持 14 至 9999 个残基的输入链。使用前请查看 [DISOPRED3 使用条款](https://github.com/psipred/disopred/blob/d4eb64cd16500d09c3743e16b637feac1be8f8e3/LICENSE)。本地裁剪时关闭 [BLAST+ 用量报告](https://www.ncbi.nlm.nih.gov/sites/books/NBK569851/)。

</details>

### MSA 服务与认证

**内网 MSA DB Server** 支持通过 `POST /msa/a3m` 直接返回比对。将服务根地址写入 `~/.config/structppi/msa.toml`，之后照常运行 `structppi msa` 即可。设置了 `XDG_CONFIG_HOME` 时，文件位置为 `$XDG_CONFIG_HOME/structppi/msa.toml`。

```toml
url = "http://192.168.1.10:8000"
# Linux 上如需指定访问内网的网卡，取消下一行注释并填入实际名称
# interface = "eth0"
```

本机配置使用可信内网的 HTTP 地址，需填写私有 IPv4 地址。客户端直接读取并校验 A3M。内网请求不使用 HTTP 代理，不跟随重定向。指定网卡只影响发往该服务的连接。单独使用内网服务时，只把缓存中缺少的序列发给它，失败后不会自动切换到公共服务。

服务选择顺序为 `--msa-server`、环境变量 `MMSEQS_SERVICE_HOST_URL`、本机配置。`--msa-server local` 指定上述内网配置，`--msa-server colabfold` 只使用公共 ColabFold。显式选择其他 URL 时，使用该地址的 ColabFold 兼容接口。`--msa-offline` 始终只读缓存。

三项都未配置时，程序依次使用 ColabFold（`https://api.colabfold.com`）和 DeepFold plmMSA（`https://plmmsa.deepfold.org/v2/colabfold/plmmsa`）。只有在首个服务失败时才把受影响的序列提交给备用服务。两个公共服务均使用匿名请求。[ColabFold](https://github.com/sokrypton/ColabFold#faq) · [DeepFold plmMSA](https://github.com/DeepFoldProtein/plmMSA#drop-in-msa-server-for-folding-engines)

| 需求 | `msa` | `run`、`bench`、`screen` |
| --- | --- | --- |
| 只向指定服务发送序列 | `--msa-server URL` | `--msa-server URL` |
| 同时使用内网和公共 ColabFold | `--msa-server local colabfold` | `--msa-server local colabfold` |
| 设置每条序列在每个服务的超时（默认 3600 秒） | `--timeout` | `--msa-timeout` |
| 设置总并发上限（默认 4） | `-n` 或 `--cpu` | `--msa-cpu` |

#### 内网和 ColabFold 并发

**启用后，部分未缓存序列会发往公共 ColabFold。** 请确认整批序列都允许外发。仅可在内网处理的数据请用 `--msa-server local`。内网配置缺失或无效时，双服务模式会在提交前报错。

```bash
structppi msa -i proteins.fa --msa-server local colabfold -o alignments
structppi bench pairs -i pairs.tsv --msa-server local colabfold -o results/pairs
```

程序先去重、读取缓存，再把缺失的序列放入一个队列。第一条由内网处理，第二条可交给 ColabFold。两端按空闲情况继续取任务，每条序列同时只在一端运行。默认总并发为 4，通常是内网 3 条、ColabFold 1 条。只有一个并发名额或只缺一条时，优先使用内网。自建 ColabFold 兼容服务也可用 `--msa-server URL colabfold`。

公共端超时、请求失败或返回无效 A3M 时，当前序列转回内网重试一次，本批后续请求都走内网。内网失败项会报错，不会转发到公网。双服务模式不会自动启用 DeepFold 备用服务。两端数据库版本可能不同。需要复现实验时请保留生成的 A3M，并用 `--msa-dir` 和 `--msa-offline` 复用。可在 `msa.log` 查看各序列的来源。

公共 ColabFold [要求从同一 IP 串行提交](https://github.com/sokrypton/ColabFold#faq)。共享同一用户缓存目录的进程会自动协调，公共名额被占用时双服务模式继续在内网取任务。不同用户或主机共用同一个公网 IP 时仍需自行协调。大批量任务建议使用[本地服务](https://github.com/sokrypton/ColabFold/wiki#local-msa-generation)。

<details>
<summary>连接需要 HTTP Basic 认证的自建 MSA 服务</summary>

在 Bash 中输入服务提供的账号和密码，将示例 HTTPS 地址替换为实际地址。客户端只对指定的自建服务使用凭据。

```bash
read -r -p 'MSA username ' STRUCTPPI_MSA_USERNAME
read -r -s -p 'MSA password ' STRUCTPPI_MSA_PASSWORD
printf '\n'
export STRUCTPPI_MSA_USERNAME STRUCTPPI_MSA_PASSWORD
structppi msa -i query.fa target.fa --msa-server https://msa.example.org/api/msa \
  --result-dir results/pair-ab
```

</details>

## 带标签的蛋白对

`bench pairs` 读取与 `run` 相同的两列或三列配对表。前两列直接使用序列，第三列标签可省略，提供时只能是 `0` 或 `1`。支持 TSV、CSV 或按空格分隔的 TXT，表头可省略。

```tsv
protein1	protein2	label
AEKLAEELAKKLAE	GSVTQANLSTGQVA	1
GSVTQANLSTGQVA	GSVTQANLSTGQVA	0
```

默认的 `--mode struct` 保留结构预测和界面评分。只需要最大链间接触概率时，使用 [`--mode concat`](#按最大链间接触概率评分)。

以上序列和标签仅供演示文件格式。程序不会用标签选择模型、筛掉样本或调整分数。重复的有序序列对只预测一次，输出保留原始行序、前两列内容、标签和重复次数。交换两条链的顺序会形成另一项任务。

```bash
# 在同一批蛋白对上比较 AF2 单体版 pTM 和 AF2M v3
structppi bench pairs -i pairs.tsv --model af2 af2m -o results/comparison

# 直接输入序列，使用本地模型，输出 results/scores.tsv
structppi bench pairs -i pairs.tsv -o results/scores.tsv --model af2m boltz-2

# 更换表格或输出目录时，显式复用上次已完成的预测
structppi bench pairs -i new_pairs.tsv -o results/new --model af2m boltz-2 \
  --reuse-from results/scores.work

# 共享比对、末端裁剪和多卡推理
structppi bench pairs -i pairs.tsv -o results/labelled \
  --model simplefold2 boltz-2 af2m --seed 11 22 33 \
  --msa-dir results/shared/msa --msa-offline --crop \
  --devices 0,1
```

| 选项 | 行为 |
| --- | --- |
| `--mode` | `struct`（默认）预测结构并计算界面指标。`concat` 直接从链间接触图提取最大概率，不生成结构。 |
| `--model` | `struct` 默认用 `af2m`，`concat` 默认用 `ptxm` 和 `ef2.1-fast`。可指定一个或多个模型，`all` 表示当前模式支持的全部模型。 |
| `--reuse-from DIR` | 从另一次 `bench pairs` 的结果目录、`.work` 目录或对应的 TSV 只读复用预测。`concat` 也接受 `screen --contacts` 的结果目录或 `screen.tsv`。可重复指定，按命令行顺序选取第一个通过校验的结果。默认只检查当前输出目录。 |
| `--msa`、`--no-msa` | `struct` 中支持 MSA 的模型默认共享比对，可用 `--no-msa` 关闭。`concat` 默认只用序列，可用 `--msa` 或 `--msa-dir` 给 Protenix Mini 提供比对。ESMFold2 系列的两个 Fast 模型始终只接收序列。续跑旧的单序列任务时也要加 `--no-msa`。 |
| `--msa-dir DIR`、`--msa-offline` | 从共享目录导入已有比对，缺项默认由 MSA 服务补齐。加 `--msa-offline` 可禁止发送序列。 |
| `--crop` | 等同于 `--trim-disorder`，用 [DISOPRED3](#可选的无序末端裁剪) 裁剪两条链。裁剪需要含同源序列的 MSA。配合 `--no-msa` 时只用缓存裁剪，模型仅接收裁剪后的序列。 |
| `--seed 11 22 33` | 每个模型运行三个种子。默认使用模型各自的种子，SimpleFold2 默认 42。主表对每项指标取各种子的中位数，逐种子原值保存在明细表。 |
| `--pae-cutoff`、`--dist-cutoff` | 仅用于 `struct`，调整 ipSAE 的 PAE 和距离阈值，默认各 10 Å。改阈值后重跑会复用已校验的预测。 |

### 按最大链间接触概率评分

```bash
# 默认用两个模型，分别输出一列分数
structppi bench pairs -i pairs.tsv --mode concat -o contacts.tsv

# 只用一个模型，并优先从之前的接触图筛选结果中读取匹配的矩阵
structppi bench pairs -i pairs.tsv --mode concat --model ptxm \
  --reuse-from results/contacts -o results/labelled-contacts
```

每个模型、每个种子的 `score` 等于 `contacts.npy` 中的最大值，即所有跨链残基对中最高的预测接触概率。矩阵只含链间区块，行对应表格第一条链，列对应第二条链。两个模型沿用 [`screen --contacts` 的接触定义](#链间接触图)。这个值描述最可能接触的一对残基，不能直接当作两条蛋白的互作概率。

主表默认输出 `protein1`、`protein2`、可选的 `label`、`protenix-mini_score` 和 `esmfold2.1-fast_score`。多个种子先分别取各自矩阵的最大值，再按模型取中位数。两个模型的分数分开保存。`bench_tasks.tsv` 的 `score` 和 `prediction` 分别记录单个种子的原始分数和矩阵路径。

### 表格输出

`-o results/labelled` 在该目录写入 `bench.tsv` 和工作文件。`-o results/scores.tsv` 直接写入指定 TSV，工作文件保存在旁边的 `results/scores.work/`。再次运行可复用匹配的预测。更换序列对、切换 `struct` 和 `concat`、调整裁剪或模型的 MSA 模式时请使用新的结果目录。

使用 `--reuse-from` 时，程序先检查当前目录，再按有方向的序列对查找旧预测。行序和标签可以变化。程序会核对模型、后端、权重记录、种子、推理参数、比对和裁剪信息，校验结构与置信度文件或链间接触矩阵，向新目录写入独立副本，并按当前模式评分。缺失、损坏或不匹配的预测会重新计算。`bench_tasks.tsv` 中的 `inference` 列将复用项标为 `reused`，`infer*.log` 记录具体来源。请为副本预留磁盘空间。

- 主表保留 `protein1`、`protein2` 和输入中可选的 `label`，后续列按 `模型名_指标名` 命名，例如 `af2m_ccc`、`boltz-2_ipsae`、`simplefold2_lis`。`struct` 下每个模型提供 `iptm`、`ptm`、`mean_plddt` 和[八项界面分数](#界面评分) `ipsae`、`pdockq`、`pdockq2`、`lis`、`clis`、`ilis`、`reactifptm`、`ccc`。
- `struct` 下，使用 `cf-af3` 的模型和 SimpleFold2 还提供 `ranking_score`、`has_clash` 和 `fraction_disordered`。SimpleFold2 额外提供 `gpde`、`complex_iplddt` 和 `complex_ipde`，并保留逐残基 PAE 文件用于界面评分。
- `bench_rows.tsv` 将输入数据行号（从 1 起，不含表头和空行）映射到唯一配对。`bench_tasks.tsv` 按配对、模型和种子列出分数、状态、预测路径、日志和失败原因。
- 缺失的指标留空。某模型任一种子失败时，该行该模型的汇总列全部留空，其他行和模型正常写入，命令返回 1。后续计算分类指标时请先检查缺失值及有效样本数。跨模型比较时建议使用各模型都成功的公共样本。

## DockQ 基准比较

`bench structure` 批量预测目录中的复合物，并用已知结构检验预测结果。每个参考文件是一个复合物，程序自动读取第一个坐标模型中的全部蛋白链，保留链的顺序和拷贝数。每个模型、每个种子对这份复合物预测一次。支持 MSA 的模型默认使用序列和 MSA，传入 `--no-msa` 可只用序列。随后 DockQ 将整份预测与参考结构对齐，为参考中有接触的每个链界面分别评分，并给出整个复合物的 GlobalDockQ。[DockQ](https://github.com/wallnerlab/DockQ)

若当前环境没有 DockQ，程序会在首次评分时自动准备 DockQ 2.1.3。仅使用 `bench pairs` 时无需 DockQ。

```bash
# 批量预测目录中的所有参考复合物，默认使用 AF2M
structppi bench structure -i cifs/ -o results/bench

# 同一目录可混放 .pdb、.cif 和 .mmcif。每个参考结构都运行两个模型、两个种子
structppi bench structure -i cifs/ -o results/bench-set \
  --model af2m simplefold2 --seed 11 22

# 单个多链文件也可直接运行。4INS 的 A、B、C、D 链一起预测
structppi bench structure -i 4INS.pdb --model boltz-2 -o results/bench-4ins
```

目录模式读取一级目录内的结构文件，扩展名忽略大小写。每个文件可以有不同的链名和链数。同一条序列在整批数据中共用一份 MSA。序列优先取自 mmCIF 聚合物记录或 PDB 的 `SEQRES`，缺少记录时使用有坐标的残基。若要评估生物学组装，请直接提供该组装的坐标文件。只想单独预测某个子复合物时，可加 `--chains A B`。仅含一条蛋白链的文件会在结果表中标出原因。[4INS 参考结构](https://www.rcsb.org/structure/4INS)

一个复合物的所有比对齐备后，就可以开始预测，无需等待其他复合物。常驻进程异常退出时会记录失败，后续请求可以重启进程。对于 `cf-af3` 一次返回的多个种子，程序会检查各自的结构、链序列和置信度，只单独重试缺失或校验失败的种子。

每个案例的推理结束后，DockQ 可以与后续推理并行。相同案例内的多个种子按顺序评分，独立案例最多同时处理 `--score-workers` 个。汇总文件按参考文件、模型和种子的原始顺序写入。

| 结果目录中的文件 | 用途 |
| --- | --- |
| `bench.tsv` | 每个复合物、模型、种子一行。`DockQ` 是该复合物所有参考界面的平均分（0–1），`n_interfaces` 是参与评分的界面数。`prediction` 给出整份预测的路径，`inference` 显示常驻推理、原生批处理、逐份运行或缓存复用。 |
| `bench_interfaces.tsv` | 每个参考界面一行，含原文件链名、匹配的模型链名、该界面的 DockQ、原生接触恢复比例 `fnat`、界面 `iRMSD` 和配体链 `LRMSD`（Å）。同一份预测的各界面使用同一个整复合物链映射。 |
| `bench_summary.tsv` | 按模型和种子报告成功数及平均 DockQ。`n_common` 和 `mean_DockQ_common` 仅使用所有模型和种子都成功评分的参考文件，便于直接比较。 |
| `msa/`、`cases/<参考文件名>/` | 整批共享的 A3M，以及每个复合物的输入序列、用于评分的 `native.cif` 和模型预测。多链序列保存在 `chains.fa`，双链输入沿用 `query.fa` 和 `target.fa`。 |
| `bench.log`、`msa.log`、`infer.log`、`dockq.log` | 总进度以及各执行阶段的参数和输出。失败条目的 `stage` 与 `reason` 可在 `bench.tsv` 查看，其他参考会继续运行。 |

已有比对可用 `--msa-dir /path/to/msa` 导入，缺少的序列按常规 MSA 流程补齐。重跑同一命令会复用匹配的 MSA 和推理结果，并用本次参考重新评分。若已有独立安装的 DockQ 2，可用 `--dockq-bin /path/to/DockQ` 指定。[DockQ 安装依赖](https://pypi.org/project/dockq/2.1.3/)

## 界面评分

程序按链对计算界面分数。再次评分时会检查阈值、结构、PAE、评分脚本和可选的 pLDDT 与置信度摘要。更换或移除分文件输入、缺少逐残基报告或 PyMOL 文件时，会重新计算对应的预测。更新评分脚本后，第一次评分也会重新计算。

| CSV 列 | 含义 |
| --- | --- |
| `ipsae` | 基于跨链预测对齐误差（PAE）估算界面置信度。 |
| `pdockq`、`pdockq2` | 根据界面接触和模型置信度估算对接质量。旧列名 `pdcokq` 与 `pdockq` 对应。 |
| `lis`、`clis` | LIS 汇总 PAE ≤ 12 Å 的跨链残基对。cLIS 进一步要求 Cβ 距离 ≤ 8 Å，甘氨酸使用 Cα。 |
| `ilis` | 分别对两个链方向的 LIS 和 cLIS 取平均，再计算二者的几何平均。 |
| `reactifptm` | 对 Cβ 距离 < 8 Å 的跨链接触计算基于 PAE 的 TM 分数，取两个方向的最大值。 |
| `ccc` | 高置信度接触数（confident contacts count）。统计满足原子接触条件且定向 PAE < 4 Å 的跨链蛋白质残基对，每对只计一次。 |
| `ipsae_error` | 评分失败的原因。 |

CSV 还保留后端提供的原始置信度摘要。对旧的多链输入，CSV 汇总首个链对，逐链对报告保留全部链对。[ipSAE](https://github.com/DunbrackLab/IPSAE) · [pDockQ2](https://doi.org/10.1093/bioinformatics/btad424) · [AFM-LIS](https://github.com/flyark/AFM-LIS) · [ReactifpTM](https://doi.org/10.1093/bioinformatics/btag862)

### CCC 高置信度接触数

对已有预测运行 `structppi score --result-dir results/pair-ab`，即可在 `score/scores.csv` 查看 `ccc`，无需重新推理。`bench pairs --mode struct` 的主表按模型汇总各个种子的中位数，单个种子的整数计数保存在 `bench_tasks.tsv`。仅有接触概率矩阵的 `concat` 模式无法计算 CCC。

[Lambourne 等人（2026）](https://www.nature.com/articles/s41467-026-70942-x)采用 Interactome3D 的接触定义。两条蛋白链上任意一对碳原子距离 ≤ 5.0 Å、氮和氧距离 ≤ 5.5 Å（包含 ≤ 3.5 Å 的氢键），或两个半胱氨酸的硫原子距离 ≤ 2.56 Å，即视为残基对接触。只使用结构中实际提供的原子，缺少侧链时可能低估接触数。

论文结果部分写作 PAE ≤ 4 Å。这里与方法部分和[作者分析代码](https://github.com/CCSB-DFCI/ai-interactome-experimental-assessment/blob/main/notebooks/alphafold_multimer_utils.py)一致，严格取 PAE < 4 Å。明细的 `asym` 行分别显示两个方向，`max` 行和 CSV 的 CCC 取报告中 `Chn1` 到 `Chn2` 的方向（通常为 A 到 B）。`--pae-cutoff` 和 `--dist-cutoff` 不改变 CCC。作者在 YeRI 的 AlphaFold2 预测中以 **CCC ≥ 5** 筛选高置信度结构，其他模型和数据集需单独验证该阈值。

## 常见问题

| 遇到的情况 | 下一步 |
| --- | --- |
| `doctor` 找不到 CUDA 后端 | 激活安装项目的环境，运行 `structppi update`，用 `structppi doctor --quick` 检查驱动和程序路径。 |
| 权重下载失败或磁盘空间不足 | 用 `structppi doctor --quick` 查看当前路径和可用空间。可用 `structppi models install --model af2m --weights-dir /path/to/weights` 选择并保存其他路径。 |
| MSA 超时、认证失败或缺少 `0.a3m` | 从 `msa.log` 找到失败的序列、服务地址和错误原因。检查自建服务的凭据或切换服务，再用原结果目录重试。 |
| CUDA 后端报告显存不足 | 查看 `infer.log` 和 `nvidia-smi`。单独运行失败的模型，确认可用显存。 |
| 更新后遇到 `Legacy prediction has no recorded parameters` | 旧预测仍可用 `score` 打分。需要一份带参数记录的新预测时，在同一目录显式指定 `--seed`。 |
| `Model output already exists` | 同名预测的设置不匹配或输出不完整时，为新预测选择另一个结果目录，需要时用 `--msa-dir` 复用原比对。 |

<details>
<summary>源码构建和旧脚本兼容</summary>

- **源码构建。** 需要自行编译 CUDA 后端时，在仓库中运行 `python main.py doctor create --model af2m`。旧命令 `check` 和 `creat` 仍可用。已安装的 Toolkit 可通过 `CUDA_HOME` 指定。Conda 下载返回 HTTP 503 时，`create` 会尝试 NVIDIA 主频道。如果下载仍然失败，可在频道恢复后重试。要使用先前保存的环境，将 `STRUCTPPI_ENV_DIR` 指向包含 `runtime.json` 的目录。[CUDA 后端编译说明](https://github.com/sokrypton/colabfold-cuda#install)
- **兼容入口。** `create` 仍对应 `doctor create`，`ipsae` 对应 `score`，`evaluate-screen` 对应 `bench screen`。旧的 `to-infer`、`to-proteinx`、`to-infer-pairs` 共用 `export` 实现。旧导出命令也会报告缺失比对，避免无提示地漏掉配对。
- **旧嵌入缓存。** 需要处理原有两阶段的 `.pt` 文件时，仍可运行 `esmfold2-embed`、`esmfold2-fold`。常规推理直接用 `--model esmfold2`。
- **历史 MSA。** 现有比对可直接按内容查找。若确需移动历史目录，可先运行 `python tools/rename_msa.py msa_out --dry-run` 预览，确认后去掉 `--dry-run`。`rename-msa` 仍然可用。
- **项目配置。** 权重来源、模型参数、MSA 服务顺序、文件名、目录布局和评分阈值统一定义在 [config.py](scripts/config.py)。
- **运行测试。** 在仓库环境中安装 pytest 后运行 `python -m pytest -q tests`。测试使用本地模拟的 MSA 服务和 CUDA 后端。

</details>
