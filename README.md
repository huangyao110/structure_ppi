# structppi

给定两条蛋白质序列，`structppi` 可以生成或复用多序列比对（MSA），在本地 GPU 上预测复合物结构，并计算链间界面评分。一次运行使用一个结果目录，同一对链可以用多个模型和随机种子重复预测。

[快速开始](#快速开始) · [命令](#命令速查) · [导出](#导出外部程序的输入) · [ESMFold2](#esmfold2-后端) · [SimpleFold2](#simplefold2-模型) · [筛选](#初筛与复筛) · [筛选评估](#离线评估初筛) · [多卡](#单机多-gpu-推理) · [升级](#更新已安装的包) · [模型与随机种子](#模型与参数) · [结果与日志](#结果与日志) · [分步运行](#分步运行) · [带标签的蛋白对](#带标签的蛋白对) · [DockQ 基准比较](#dockq-基准比较) · [可选的无序末端裁剪](#可选的无序末端裁剪) · [界面评分](#界面评分) · [常见问题](#常见问题)

## 快速开始

### 环境安装

推荐在带 NVIDIA GPU 的 Linux 机器上使用 **Python 3.12**。Conda 提供独立环境，pip 安装 Python 依赖和预编译的 LocalFold 推理程序。

```bash
conda create -n structppi python=3.12 pip -y
conda activate structppi
git clone https://github.com/huangyao110/structure_ppi.git
cd structure_ppi
python -m pip install .
structppi doctor --model af2
```

`doctor` 自带两条短肽和对应的 A3M，首次运行会下载缺少的模型权重。看到 `Sample inference and scoring passed for af2`，就可以在 `doctor-results/sample-*/` 查看这次 GPU 推理的结构和评分。

<details>
<summary>系统要求和其他环境检查</summary>

主流程支持 Python 3.11 及以上版本。Linux 预编译包支持 x86_64 和 aarch64，需要 glibc 2.28 或更新版本、计算能力 ≥ 7.5 的 NVIDIA GPU（如 T4）和 580 或更新的驱动。用 `nvidia-smi` 查看驱动版本。权重下载和解压需要系统提供 `curl`、`gzip` 和 libzstd。[LocalFold 预编译包说明](https://pypi.org/project/localfold/0.1.4/)

| 想检查什么 | 命令 |
| --- | --- |
| Python、GPU、依赖和本地权重缓存 | `structppi doctor --quick` |
| 从远程 MSA 到最终评分的完整流程 | `structppi doctor --model af2 --live-msa` |
| 两个模型的实际推理 | `structppi doctor --model af2 --model boltz-2` |
| 指定权重缓存和样例结果目录 | `structppi doctor --model af2 --weights-dir /data/weights --result-dir results/doctor` |

默认权重缓存是 `~/.cache/localfold`。如果指定了其他目录，在后续的 `run` 或 `infer` 命令中传入同一个 `--weights-dir` 即可复用。

</details>

### 预测一对蛋白质链

将两条链分别保存为 `query.fa` 和 `target.fa`，每份 FASTA 各一条序列。序列使用标准氨基酸字母，未知残基写作 `X`，有比对间隙时先去掉间隙。在 FASTA 所在目录运行 AF2，结果会写入 `results/pair-ab/`。

```bash
structppi run -q query.fa -t target.fa --model af2 --result-dir results/pair-ab
```

`run` 先准备 MSA，再启动推理。每份预测保存或复用后就可以开始评分，同时 GPU 继续运行后续任务。缺少比对的序列会发送给 ColabFold，失败或超时的序列由 DeepFold plmMSA 重试。运行后先打开结果目录顶层的 `summary.tsv`。其中的 `af2.structure` 可直接定位代表结构，`tasks.tsv` 记录每个模型和种子的进度、错误及缓存复用情况。[MSA 服务与认证](#msa-服务与认证)

### 先预览任务数量

`run --dry-run` 读取 FASTA，按记录数计算 query × target 组合数，按序列内容统计唯一链数，再计算所选模型和种子的预测次数。预览只读取输入文件，可以省略结果目录。

```bash
structppi run -q queries.fa -t targets.fa --model af2 --model boltz-2 --seed 1 2 3 --dry-run
```

若 2 条 query 和 3 条 target 各自没有重复序列，预览会显示 6 个候选、36 次预测。实际执行时使用同一份计划。单对输入保留原有目录结构，任一侧有多条记录时自动启用批处理。

```bash
structppi run -q queries.fa -t targets.fa --model af2 --model boltz-2 \
  --seed 1 2 3 --devices 0,1 --result-dir results/direct
```

批量 `run` 和 `screen` 根据有序的 query、target 序列去重。相同内容的不同 ID 共享第一次出现的 `canonical_pair`，A+B 与 B+A 仍是独立输入。每条原始记录的组合都可在 `pairs.tsv` 找到，序号按输入顺序生成。`pair_plan.json` 保存输入顺序和摘要。输入变更请换目录。

| 批处理输出 | 用途 |
| --- | --- |
| `msa/` | 全批次共用，每条唯一序列只需准备一次比对 |
| `pairs/<pair>/` | 批量 `run` 的双链 FASTA、预测、评分快照和单对报告 |
| `pair_tasks.tsv` | 每个实际执行的候选、模型、种子的状态、失败原因和相对结构路径 |
| `batch_metrics.json` | 本次调用的墙钟时间、分配的 GPU 小时、完成数、复用数和每 GPU 小时新完成的预测数 |

同一批次的预测共享后端耗时，不能累加任务行的 `infer_seconds` 来估计总时间。重跑原命令可复用通过校验的预测。

## 命令速查

| 用途 | 入口 |
| --- | --- |
| 单对或批量预测及评分 | `run` |
| 初筛、导出候选和可选复筛 | `screen` |
| 逐行追加分数、DockQ 结构基准、离线筛选评估 | [`bench pairs`](#带标签的蛋白对)、[`bench structure`](#dockq-基准比较)、[`bench screen`](#离线评估初筛) |
| 分步准备比对、裁剪、推理、评分 | `msa`、`trim`、`infer`、`score` |
| 准备外部推理程序的输入 | `export` |
| 诊断、创建受管环境、更新安装 | `doctor`、`doctor create`、`update` |

旧脚本仍可使用 `bench -i ...`，程序根据文件类型选择表格评分或结构基准。离线评估需要明确使用 `bench screen`。使用 `structppi bench --help` 查看三种模式，使用 `structppi bench pairs --help` 等命令查看各自的参数。

### 更新已安装的包

在安装 structppi 的 Conda 环境中运行 `structppi update`，会把当前环境里的软件包升级到 GitHub `main` 的最新提交。升级后用 `structppi --version` 查看安装版本。

`0.9.0` 将 SimpleFold2 加入统一的模型列表。`--model all` 会同时选择六个模型，需先配置下方的 Apple 环境。只使用原有模型时，可重复指定 `--model`。旧版表格基准单独保存的 SimpleFold2 结果会保留，新版首次运行会在各配对目录中重新生成标准预测。资源有限时，参见[控制批量推理和并发评分](#控制批量推理和并发评分)。

```bash
conda activate structppi
structppi update
structppi --version
```

**从 0.5.0 升级并使用 DockQ 基准比较。** 先执行上面的 `structppi update`。看到 0.7.0 或更高版本后，在推荐的 Python 3.12 环境中运行以下命令安装基准比较依赖。后续用同一条命令即可一起更新软件包和这些依赖。

```bash
structppi update --with-bench
structppi bench --help
```

如果旧版提示「未知子命令: update」，先通过 pip 完成首次升级。此后即可使用 `structppi update`。

```bash
python -m pip install --upgrade "git+https://github.com/huangyao110/structure_ppi.git@main"
```

`python main.py update` 也会升级当前 Python 环境中的软件包，随后可直接用 `structppi` 运行新版。若继续通过本地源码 `python main.py` 运行，请在克隆目录执行 `git pull --ff-only origin main` 同步源码。

## SimpleFold2 模型

`simplefold2` 可以单独运行，也可以与 AF2 等模型一起运行。`infer`、`run`、带标签的蛋白对评分和 DockQ 结构基准都接受 `--model simplefold2`。`simplefoldv2`、`simplefold-v2` 和 `sf2` 是同一模型的别名，输出统一使用 `simplefold2`。

默认使用 Apple 的 3B 检查点和种子 42。`--sf-model` 只切换 Apple 检查点，`--cache-dir` 指定 Apple 权重缓存。Apple 的置信模型以 3B 的结构训练和验证。使用小模型时，先在自己的阳性和阴性对照上测量入围召回率。权重按 Apple 的科研许可提供。[SimpleFold2 文档](https://github.com/apple-aiml-research/ml-simplefold#confidence-scores) · [模型许可](https://github.com/apple-aiml-research/ml-simplefold/blob/main/LICENSE_MODEL)

在独立的 Python 3.12 环境中安装 Apple 后端。在原有 StructPPI 环境设置 `SIMPLEFOLD2_PYTHON`，也可以在命令中指定 `--simplefold2-python`。默认 3B、置信模型和两个语言模型的公开权重文件共约 54 GB，首次运行前请为缓存预留空间。

```bash
conda create -n simplefold2 python=3.12 pip
conda run -n simplefold2 python -m pip install \
  'simplefold2 @ git+https://github.com/apple-aiml-research/ml-simplefold.git@68e42288b5b29967f73e1bb71b0d34f06ce602e8'
export SIMPLEFOLD2_PYTHON="$(conda run -n simplefold2 python -c 'import sys; print(sys.executable)')"

structppi doctor --model simplefold2 --quick

# 单独预测和评分，直接使用序列
structppi run -q query.fa -t target.fa --model simplefold2 --no-msa -o results/sf2

# 让两个模型使用同一份 MSA 和相同的种子
structppi run -q query.fa -t target.fa --model af2 --model simplefold2 \
  --seed 11 22 -o results/compare

# 单独推理后再进行界面评分
structppi infer -q query.fa -t target.fa --model simplefold2 --no-msa --result-dir results/sf2-infer
structppi score --result-dir results/sf2-infer
```

普通预测在 `infer/simplefold2/` 中保存结构、完整 PAE、置信度摘要和 `prediction.json`。与其他模型一样，显式种子会附在目录名后。修改评分阈值后可直接用 `score` 重算。使用受管环境时，`doctor create --model simplefold2` 可以单独登记并验证 Apple 解释器，无需编译其他模型的程序。不带 `--model` 的 `doctor create` 保留原来的安装范围。

默认 `--sampler cuda-graph` 保留 Apple 的权重、扩散步数和数值精度，在同一候选的采样步中复用 CUDA Graph，并从 CPU 调度分支，避免逐步读取 GPU 标量。用 `--sampler reference` 与 Apple 原版采样器对照，每次使用新的结果目录。SimpleFold2 初筛保留的上游 `run_metadata.json` 记录每对链的 `sample_s`、`confidence_s` 和峰值 GPU 显存。冷启动还包含 Triton 编译和权重加载，比较吞吐时应分别记录。显存受限时可用 `--offload-plm`，代价是额外的 CPU/GPU 权重传输。

CUDA Graph 路径运行在 Apple 的 PyTorch 后端。现有 `cf-ef2` 的语言模型接口聚合 37 个状态，Apple 的 SimpleFold2 使用 81 个 ESM-C 状态和单独的 E1 分支。移植为独立 C++/CUDA 可执行文件需要适配语言模型接口、权重、结构主干及置信模型。[LocalFold ESMFold2 接口](https://github.com/sokrypton/colabfold-cuda/blob/d136a12e8f5b71f02815318601f29fe069fb5177/ef2/src/shim.cuh) · [Apple 语言模型维度](https://github.com/apple-aiml-research/ml-simplefold/blob/68e42288b5b29967f73e1bb71b0d34f06ce602e8/simplefold2/model/plm/dims.py)

## 初筛与复筛

`screen` 对两个 FASTA 的记录做笛卡尔积，用一个模型的 ipTM 排名。为减少初筛耗时，默认选择 SimpleFold2，每个候选只保留结构和排名所需的置信度结果，省去完整 PAE 的导出。用 `--model` 可以选择六个模型中的任意一个。需要为全部候选计算界面分数时，直接用 `run`。

```bash
# 默认用 SimpleFold2 初筛，取前 10 对交给 AF2
structppi screen -q queries.fa -t targets.fa -o results/screen \
  --top-k 10 --refine-model af2 --offload-plm

# 也可以用 Boltz-2 初筛，再用 SimpleFold2 复筛
structppi screen -q queries.fa -t targets.fa -o results/reverse \
  --model boltz-2 --top-k 10 --refine-model simplefold2 --refine-seed 11 22 --no-msa
```

初筛默认使用单序列。`--msa-dir` 可复用本地 A3M。SimpleFold2 初筛允许部分链缺少比对，其他初筛模型需要两条链的缓存都齐备。复筛默认按 `run` 的规则补齐 MSA，加 `--no-msa` 让两个阶段都只使用序列。

`screen.tsv` 记录初筛模型、种子、ipTM、排名、结构路径和失败原因。`--top-k` 将入围配对的双链 FASTA 写入 `selected/`。可重复指定 `--refine-model` 或用 `--refine-model all` 复筛，结果沿用 `selected/<pair>/af/`，明细见 `pair_tasks.tsv`。`--seed` 指定初筛种子，`--refine-seed` 指定复筛种子。旧选项 `--af-model` 和 `--af-seed` 仍可用。

同一有序序列对只占一个名额。别名行的 `inference` 为 `alias` 且 `selected=0`。只有全部独立候选评分成功才启动复筛。`screen_metrics.json` 中的 `screen_complete` 表示排名完整，`complete` 表示所有请求的阶段都已完成。

失败后用原命令重跑同一目录即可恢复。SimpleFold2 的初筛重试保存在 `simplefold2/retry_*/`，其他模型从 `ranking/` 复用校验通过的标准预测。若目录缺少 `pair_plan.json`，或改变了输入顺序、初筛模型、采样器、种子、比对内容或导出名额，请使用新目录。只想比较不同 K 时可使用下方的离线评估。

### 离线评估初筛

`bench screen` 只读取已有结果，无需启动模型。可以用全量预测作对照，或提供独立标注，也可同时提供两者。对照目录应由同一批多记录 FASTA 的 `run` 生成，覆盖所有独立候选。比较成本前，请确保两个目录使用同样的下游模型和种子。

```bash
structppi bench screen -i results/screen --baseline results/direct -o evaluation.json
structppi bench screen -i results/screen --labels pairs.tsv --top-k 5
```

- `--labels` 可直接复用 [`bench pairs` 的三列输入](#带标签的蛋白对)。前两列可以是初筛 FASTA 里的 ID 或原始序列。若使用其他 ID，加 `--fasta proteins.fa` 映射到序列。输入顺序可以变化，仍按有方向的序列对匹配。相同配对的别名和重复行只计一次，标签冲突会报错。
- 同时兼容带表头的两列 TSV（`pair`、`label`），每个 `canonical_pair` 恰好一行。两种格式都要求阳性为 1，阴性为 0，覆盖所有候选，包括落选者。无阳性时召回率为 `null`。报告给出入围阳性数、漏选数、Recall@K 和 Precision@K。
- `top_k_overlap` 为各模型按种子间 ipSAE 中位数排序后，与初筛前 K 名的重合比例。同分按 pair ID 排序。旧字段 `af_top_k_overlap` 保留相同的值。只有独立的实验标注才能支持对真实相互作用召回率的判断。
- 两边都完成计算，且模型参数、种子、入围项的 MSA 与后端记录匹配时，报告可给出墙钟加速比和节省的 GPU 小时。任何一侧复用了预测或离线指定的 K 与实际复筛数量不同，就不计算加速比。请使用相同硬件和缓存条件，区分冷启动与稳态。`allocated_gpu_hours` 按各阶段的设备预算乘以墙钟时间估算，包含等待时间。

## 单机多 GPU 推理

`infer`、`run`、`bench` 和 `screen` 接受 `--devices`。编号从当前作业可见设备的 0 开始。例如作业环境设置 `CUDA_VISIBLE_DEVICES=5,3` 时，`--devices 0,1` 分别分派到卡 5 和卡 3。省略此参数沿用原来的单卡执行方式。

```bash
# 两张卡分担模型和种子，已有的单卡结果可继续复用
structppi run -q query.fa -t target.fa -o results/pair \
  --model af2 --model boltz-2 --seed 11 22 33 44 --devices 0,1

# 四张卡分担参考复合物，MSA 就绪后即可开始推理
structppi bench structure -i references/ -o results/bench --model esmfold2 --devices 0,1,2,3

# 每卡一个 SimpleFold2 副本，全部候选按 ipTM 排序后复筛前 20 对
structppi screen -q queries.fa -t targets.fa -o results/screen4 \
  --devices 0,1,2,3 --top-k 20 --refine-model boltz-2 --offload-plm
```

默认每个任务独占一张卡。若单个长复合物需要跨卡，可给 Boltz-2、Mol-1 或 ESMFold2 指定 `--devices 0,1 --gpus-per-fold 2`。四张卡加 `--gpus-per-fold 2` 会形成两个互不重叠的双卡组。每个跨卡预测单独调用支持 `--gpus=N` 的原生后端。分片宽度写入预测元数据，比较不同宽度时请使用不同结果目录。

SimpleFold2 在多卡上并行处理不同复合物或种子，每个预测使用一张卡。在 `screen` 中，`--gpus-per-fold` 仅作用于支持跨卡的复筛模型。SimpleFold2 初筛按双链总长度的平方均衡分片，每个副本只加载一次 predictor。多分片的查询、日志及 Apple 元数据在 `simplefold2/shard_*/`。开启 `--offload-plm` 时会按估算的主机可用内存限制副本数，也可用 `--sf-workers N`（别名 `--screen-workers`）设置上限。复筛分别用 `--msa-cpu`、`--devices` 和 `--score-workers` 控制比对、推理、评分的并发，评分进程数不会限制 GPU 工作进程数。

可选的 `--gpu-profile /data/structppi/gpu-history.jsonl` 在标准预测队列中记录卡组、长度和 MSA 深度区间、模型参数、批次墙钟时间和显存样本。后续运行使用同一文件，可按历史耗时和可用显存选择卡组。显存由 `nvidia-smi` 对后端进程和子进程抽样，短时峰值可能漏采。SimpleFold2 初筛的耗时及显存可查 Apple 的 `run_metadata.json`。[调度设计与性能验收](doc/multi_gpu_inference.md)

## 模型与参数

`run`、`infer`、`bench` 和 `doctor` 都可重复指定 `--model`，`--model all` 选择下表全部六个模型。下表是项目显式传入的默认参数，其余设置由 CUDA 后端和检查点决定。

| 模型参数 | 检查点 | CUDA 后端 | 默认种子 | 其他默认参数 |
| --- | --- | --- | ---: | --- |
| `af2` | `model_1_multimer_v3`（AlphaFold-Multimer v3） | `cf-af2` | 0 | 3 次 recycle，最多 512 个 MSA 聚类中心、1024 条额外序列 |
| `boltz-2` | `boltz2` | `cf-af3` | 42 | 3 次 recycle，200 个扩散步，每个种子 1 个样本 |
| `opendde-v2` | `opendde_v2` | `cf-af3` | 42 | 3 次 recycle，200 个扩散步，每个种子 1 个样本 |
| `mol-1` | `mol1` | `cf-af3` | 42 | 3 次 recycle，200 个扩散步，每个种子 1 个样本 |
| `esmfold2` | `ef2`（ESM-C 6B） | `cf-ef2` | 0 | 主干运行 4 遍，扩散调度为 200 步 |
| [`simplefold2`](#simplefold2-模型) | `simplefold2_3b` | Apple PyTorch | 42 | CUDA Graph 采样，开启置信模型 |

模型版本、权重来源和默认推理参数集中在 `scripts/config.py` 的 `MODELS` 中。每个模型使用各自上游发布的权重和许可。[项目配置](scripts/config.py) · [上游权重说明](https://github.com/sokrypton/colabfold-cuda#weights-and-their-terms) · [AlphaFold 参数许可](https://github.com/google-deepmind/alphafold#model-parameters)

### ESMFold2 后端

默认的 `--model esmfold2` 使用 `cf-ef2`。在 `run`、`infer`、`screen`、`bench pairs` 和 `bench structure` 中加 `--backend python` 可切换到 Python ESMFold2。混用多个模型时这个选项仅影响 ESMFold2。Python 后端支持按候选和种子分配多卡，每个预测使用一张卡。

在已安装 `esm` 的 Python 3.12 环境中指定解释器路径。也可在仓库中执行 `python -m pip install '.[esm-python]'` 安装可选依赖。

```bash
structppi doctor --quick --model esmfold2 --backend python --esm-python /path/to/esm/bin/python
structppi run -q query.fa -t target.fa --model esmfold2 --backend python \
  --esm-python /path/to/esm/bin/python --esm-model /weights/ESMFold2 --esmc /weights/ESMC-6B \
  --no-msa --seed 1 2 --esm-cache-dir results/embeddings -o results/esm
```

- `--esm-model` 默认使用 `biohub/ESMFold2`，`--esmc` 默认读取该模型的配置。`--ccd` 可指定包含 `ccd.pkl` 的目录。可用环境变量 `ESMFOLD2_PYTHON`、`ESMFOLD2_MODEL`、`ESMC_MODEL` 设置常用路径。
- 每批先计算每个复合物的嵌入，释放语言模型，再用结构模型处理各个种子。`--embed-seed` 控制输入特征，默认 0。`--seed` 控制折叠阶段。Python 后端沿用原两阶段命令的默认参数，20 次循环、200 个采样步。输出包含标准结构、完整 PAE、置信度和预测记录。
- 默认使用临时嵌入。指定 `--esm-cache-dir` 后，同一有序复合物可跨批次、跨命令复用嵌入。缓存按输入、比对、后端和嵌入参数区分。文件可能很大，且包含 PyTorch 序列化对象，请只使用自己信任的缓存目录。更换推理后端时请使用新的预测结果目录。

### 推理默认值和随机种子

要比较 AF2 和 Boltz-2 在不同种子下的结果，可以让两个模型分别使用种子 11、22 和 33。这样共用同一份 MSA，为同一对链生成 **6 份预测**。

```bash
structppi run -q query.fa -t target.fa \
  --model af2 --model boltz-2 --seed 11 22 33 \
  --result-dir results/replicates
```

显式指定种子时，每份结构写入独立目录，例如 `infer/af2_seed-11/fold.cif`。省略 `--seed` 时，每个模型使用默认值，目录名只含模型名，如 `infer/af2/`。`infer` 也接受相同的 `--seed` 写法。AF2 的种子控制 MSA 抽样，在比对较浅时，不同种子可能产生相同结构。

**补跑一个种子**时，在同一条命令中将列表改为 `--seed 11 22 33 44`。输入、A3M、后端、权重目录和推理参数匹配时，已有六份预测会被复用，只需为两个模型各补跑一次。每份预测的模型和种子都保存在 `score/scores.csv` 中。

### 控制批量推理和并发评分

| 参数 | 适用命令 | 默认值与作用 |
| --- | --- | --- |
| `--seed-batch-size N` | `run`、`infer`、`screen` 复筛、`bench` | 每个模型每次最多合并 8 个待计算的种子。设为 1 可逐种子运行。 |
| `--score-workers N` | `run`、`score`、`bench` | 同时最多运行 4 个评分进程。`bench` 按参考文件或蛋白对并发。长序列或可用内存较少时可以先设为 1。 |
| `--batch-size N` | 批量 `run`、`screen` 复筛、`bench` | 每批最多合并 16 个复合物。配合 `--seed-batch-size`，两项都设为 1 可逐项运行。 |

程序先检查缓存，再根据本机后端支持的参数合并任务。Boltz-2、OpenDDE-v2 和 Mol-1 使用 `cf-af3` 的独立种子样本，ESMFold2 通过 `cf-ef2` 的批次文件逐行指定种子。SimpleFold2 将相同种子列表的复合物合并到一次 Apple 调用。AF2 逐种子运行。每个种子的目录、模型参数和报告格式保持不变。重跑时只调度尚未完成或校验失败的预测。

为避免评分进程同时占用过多 CPU 线程，ipSAE 和 DockQ 子进程默认将 `OPENBLAS_NUM_THREADS`、`MKL_NUM_THREADS` 和 `OMP_NUM_THREADS` 设为 1。已设置的环境变量优先，推理后端的线程设置保持不变。

## 结果与日志

快速开始中的 AF2 预测会生成以下文件。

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
├── infer/af2/
│   ├── fold.cif
│   ├── fold.pdb
│   ├── fold_confidences.json
│   ├── fold_summary_confidences.json
│   └── prediction.json
└── score/
    ├── scores.csv
    └── af2/
```

| 想查看什么 | 打开哪个文件 |
| --- | --- |
| 本次计划完成了几项，代表结构在哪里 | `summary.tsv` 按输入对汇总，包含计划数、完成数、失败数、失败原因，以及各模型的 ipSAE 中位数、范围、有效种子数和结构相对路径。 |
| 哪个模型或种子失败，重跑时有没有使用缓存 | `tasks.tsv` 每个模型和种子一行，给出阶段、状态、原因、推理耗时、评分阈值和结构路径。`inference` 列取值为 `computed` 或 `reused`。 |
| 两条链的 MSA 是否复用、由哪个服务生成 | `msa.log` |
| 某次推理实际用的检查点、种子及参数 | `infer.log`。用脚本读取时，查看对应 `prediction.json` 的 `checkpoint` 和 `parameters` 字段。 |
| 预测结构、逐残基或逐原子的置信度 | `fold.cif` 和 `fold_confidences.json`。后者包含 PAE 和模型提供的 pLDDT。 |
| 不同模型和种子的界面评分 | `score/scores.csv` 每份预测一行。对应的评分子目录保存链对报告、逐残基报告和 PyMOL 脚本。 |

**代表结构如何选择。** 每个模型单独汇总成功评分的种子，选择 ipSAE 最接近该模型中位数的结构。多个种子并列时取较小的种子编号。例如 `af2.n` 为有效种子数，`af2.seed` 和 `af2.structure` 指向代表预测。没有有效评分时，对应结构栏留空。

两张顶层表反映最近一次 `run` 明确请求的模型和种子，运行时逐阶段刷新。要追加重复并查看完整摘要，在原命令中写上已有和新增的种子。结构、参数和比对匹配的任务会复用。单独运行 `score --result-dir` 会按新的阈值更新该计划的摘要，`score/scores.csv` 仍列出目录中所有可评分的历史预测。

三个日志均在结果目录顶层，按 PLINK 风格记录生效选项、起止时间、耗时、状态和退出码。同目录重跑时追加日志。遇到 `SKIPPED`，先查前一步的日志。如果只是一部分预测失败，`run` 会为成功的预测打分，并返回非零退出码。解决报错后，以相同命令和目录重跑即可。[PLINK 日志说明](https://www.cog-genomics.org/plink/2.0/general_usage)

同一批次的 `infer_seconds` 都从本批开始计时，到各自输出就绪为止，时间有重叠。`run` 的 `score.log` 记录推理期间已提交的评分数，耗时只覆盖推理结束后的等待和汇总。比较整轮耗时可用 `time structppi run ...`，请勿累加各行的时间。

### 结果校验和历史重算

发布前会检查蛋白链、坐标、PAE 矩阵、残基顺序、pLDDT 和置信度。受管预测保存输出的 SHA-256 及权重文件标识。匹配的旧预测首次复用时补做校验。若受管预测参数一致但输出损坏或检测到权重变化，原目录保存在 `infer/.colabfold-invalid-*`，只重算受影响的任务。输入或推理参数冲突仍会拒绝覆盖。

0.8.0 修正了链顺序可能影响 ipSAE 汇总值的问题。对于已有结果，执行 `structppi score --result-dir results/pair-ab` 可用新评分器重新评分，无需重新预测。批量结果请指定单对目录。`run` 的退出码只反映本次请求，历史错误保留在日志和 CSV 中。独立 `score` 仍检查所有历史任务。

## 分步运行

需要单独准备 MSA、更换模型或重算评分时，可以分别运行三个阶段。以下三条命令与快速开始中的 `run` 使用相同的输入和目录。

```bash
structppi msa -i query.fa target.fa --result-dir results/pair-ab
structppi infer -q query.fa -t target.fa --model af2 --result-dir results/pair-ab
structppi score --result-dir results/pair-ab
```

**准备多条序列的 MSA。** `msa -i` 接受一个或多个 FASTA、CSV 或目录。目录仅读取一级目录下的 `.fa`、`.faa`、`.fasta` 和 `.csv`，CSV 的序列列名为 `sequence` 或 `seq`。程序按序列内容去重，同一条序列只需生成一份比对。`infer` 的 `-q`、`-t` 各读取一条链。多个候选可以用批量 `run`。

**跨结果目录复用 MSA。** 假设 `inputs/` 中包含 `query.fa` 和 `target.fa`，可以先为整个目录准备比对，再为其中一对链运行推理。

```bash
structppi msa -i inputs/ --result-dir results/shared
structppi run -q inputs/query.fa -t inputs/target.fa --model af2 \
  --msa-dir results/shared/msa --result-dir results/new-pair
```

`run`、`msa` 和 DockQ 模式的 `bench` 优先使用结果目录的比对，再从 `--msa-dir` 指定的共享目录复制缺项。程序会校验 `0.a3m` 的首条序列，索引缺失或过期时仍可按内容查找。未命中的序列会提交到 MSA 服务，所得比对只写入本次输出目录。共享目录保持只读。启用裁剪时，裁剪和推理使用同一份本地比对。

**禁止外发序列。** 在 `msa`、`run`、`bench` 或 `screen` 复筛时使用 `--msa-offline`，缺少的比对会报告失败，不会向 MSA 服务发起请求。单独指定 `--msa-dir` 时，带标签的 `bench` 表格仅用缓存，其他工作流仍允许联网补齐。该选项仅限制 MSA 请求，首次运行时模型和依赖仍可能需要下载。

若希望完全离线地使用已有比对，也可以用 `infer --msa-dir` 并提前备好权重。该命令要求两条链都命中缓存，缺少时会报错。要直接用两条查询序列推理，可单独指定输出目录，例如 `structppi infer -q query.fa -t target.fa --model af2 -o results/sequence-only/infer`。

**调整评分阈值。** 在已有结果目录运行 `structppi score --result-dir results/pair-ab --pae-cutoff 8 --dist-cutoff 10` 即可重新打分。两项阈值的默认值均为 10 Å。`scores.csv` 汇总本次评分，详细报告按阈值分别保存。已有 Boltz 或兼容布局的预测可用 `structppi ipsae -i /path/to/predictions -o results/scores.csv` 评分。

也可直接对外部预测目录使用 `structppi score -i boltz_results/ -o results.csv`。

### 导出外部程序的输入

`export` 只读取已有 A3M 并写出外部模型的输入。可以使用两个 FASTA 的全组合，也可以提供两列配对表或带 0/1 标签的三列表。使用 ID 时加 `--fasta` 指定 FASTA 文件或目录，直接输入序列时可省略。标签不会写入模型输入。

```bash
structppi export -q queries.fa -t targets.fa --msa-dir results/shared/msa \
  --format proteinx -o inputs.json
structppi export --pairs pairs.tsv --fasta proteins.fa --msa-dir results/shared/msa \
  --format boltz -o boltz_inputs/
```

默认的 `proteinx` 生成一个 JSON 文件，`boltz` 为每个配对生成一份 FASTA。两种格式都引用现有比对的绝对路径，移动缓存后需重新导出。若有链缺少比对，命令会在写入前报错，可用 `msa` 补齐后重试。

### 可选的无序末端裁剪

默认使用两条全长序列运行 `msa → infer → score`。要研究去掉预测无序末端后的复合物，在 `run` 或 `infer --result-dir` 中显式加入 `--trim-disorder`。只有选用此功能时才需要安装 DISOPRED3 和 NCBI BLAST+。

```bash
structppi run -q query.fa -t target.fa --model af2 \
  --trim-disorder --disopred-dir /path/to/disopred --result-dir results/pair-ab-trimmed
```

裁剪在 MSA 完成后、推理开始前运行。缓存的 A3M 提供每个位置的进化信息。流程从比对中提取与查询残基对应的列，用 `psiblast -in_msa` 计算位置特异性评分矩阵（PSSM），再调用 DISOPRED3 的三个分类器和组合模型。默认取前 1024 条不同的有效对齐行（含查询）构建 profile，结构推理使用按保留区间裁剪的完整 A3M。这样可以省去本地 UniRef 数据库和第二次同源搜索。上游示例推荐 UniRef90，使用其他来源的比对可能改变预测边界。[DISOPRED3](https://github.com/psipred/disopred) · [上游 BLAST+ 流程](https://github.com/psipred/disopred/blob/d4eb64cd16500d09c3743e16b637feac1be8f8e3/BLAST%2B/run_disopred_plus.pl) · [NCBI 对外部 MSA 的说明](https://www.ncbi.nlm.nih.gov/books/NBK569852/)

裁剪使用 DISOPRED3 逐残基给出的无序标记 `*`，从 N 端和 C 端移除连续的无序区。这里预测的是固有无序。内部无序区保留，以维持链的连续性。无序区也可能参与结合，可以把全长预测和裁剪预测放在两个结果目录中比较。缓存只有查询序列、整条链都被判为无序或预测器失败时，这次裁剪会报错并停止后续推理。

| 输出 | 内容 |
| --- | --- |
| `trim.log` | 两条链分别使用的 profile 行数、保留区间及运行状态。 |
| `trim/query/`、`trim/target/` | `disorder.diso` 给出全长序列每个残基的预测。`trimmed.fa` 和 `0.a3m` 是实际用于推理的链和比对。 |
| `trim/trim.json` | 原始序列与 A3M 的摘要，各链的原始长度及从 1 开始、两端均包含的 `start`、`end`。裁剪后第 `i` 个残基对应原序列第 `start + i - 1` 个。 |
| `infer/<模型目录>/prediction.json` | `trim.original_residues` 记录这份结构对应的原始区间。评分针对实际送入推理的残基。 |

已有 MSA 时，可以先单独检查两条链的裁剪结果。下例复用全长预测的缓存。随后运行 `infer` 时传入相同参数和 `--trim-disorder`，即可使用已校验的裁剪结果。

```bash
export DISOPRED_HOME=/path/to/disopred
structppi trim -q query.fa -t target.fa --msa-dir results/pair-ab/msa \
  --result-dir results/pair-ab-trimmed
structppi infer -q query.fa -t target.fa --model af2 --trim-disorder \
  --msa-dir results/pair-ab/msa --result-dir results/pair-ab-trimmed
```

<details>
<summary>安装可选依赖</summary>

在激活的 Conda 环境中安装 BLAST+，并按上游许可获取 DISOPRED3 和它的近邻参考库 `dso_lib`。项目通过外部可执行文件调用 DISOPRED3。[上游安装说明和使用条款](https://github.com/psipred/disopred#readme)

```bash
conda install -c conda-forge -c bioconda blast
git clone https://github.com/psipred/disopred.git
export DISOPRED_HOME="$PWD/disopred"
curl -fL https://bioinf.cs.ucl.ac.uk/downloads/DISOPRED/dso_lib.tar.gz -o dso_lib.tar.gz
tar -xzf dso_lib.tar.gz -C "$DISOPRED_HOME"
```

若自带的 Linux 二进制与本机不兼容，可在刚克隆的 DISOPRED 目录按上游说明编译 `src/`。安装目录应包含 `bin/` 和 `data/`。近邻参考库位于其他目录时，设置 `DSO_LIB_PATH` 指向含 `.dso` 文件的目录。此适配器支持 14 至 9999 个残基的输入链。

</details>

### MSA 服务与认证

默认依次使用 ColabFold（`https://api.colabfold.com`）和 DeepFold plmMSA（`https://plmmsa.deepfold.org/v2/colabfold/plmmsa`）。提交、轮询、下载或 A3M 校验失败时，只将受影响的序列提交给备用服务。两个公共服务均使用匿名请求。[ColabFold](https://github.com/sokrypton/ColabFold#faq) · [DeepFold plmMSA](https://github.com/DeepFoldProtein/plmMSA#drop-in-msa-server-for-folding-engines)

| 需求 | `msa` | `run` |
| --- | --- | --- |
| 只向指定服务发送序列 | `--msa-server URL` | `--msa-server URL` |
| 设置每条序列在每个服务的超时（默认 3600 秒） | `--timeout` | `--msa-timeout` |
| 设置服务允许的并发数（配置默认 4） | `-n` 或 `--cpu` | `--msa-cpu` |

使用公共 ColabFold 时，客户端按服务要求串行提交。同一公网 IP 下也请依次运行各批任务。要为当前终端指定服务，可设置 `MMSEQS_SERVICE_HOST_URL`，命令行的 `--msa-server` 优先。恢复默认服务顺序时，取消该变量并省略 `--msa-server`。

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

`bench pairs` 读取 TSV、CSV 或 TXT，逐行对指定的两条链预测和评分。可以直接使用序列，也可以用蛋白 ID 配合 `--fasta`。表格模式无需参考结构和 DockQ。输入恰好三列，表头可省略，标签只能是 `0` 或 `1`。支持制表符、逗号或空格分隔。

```tsv
protein1	protein2	label
AEKLAEELAKKLAE	GSVTQANLSTGQVA	1
GSVTQANLSTGQVA	GSVTQANLSTGQVA	0
```

以上序列和标签仅供演示文件格式。程序不会用标签选择模型、筛掉样本或调整分数。重复的有序序列对只预测一次，输出保留原始行序、前两列内容、标签和重复次数。交换两条链的顺序会形成另一项任务。

```bash
# 直接输入序列，使用本地模型，输出 results/scores.tsv
structppi bench pairs -i pairs.tsv -o results/scores.tsv --model af2 --model boltz-2

# 使用 ID、共享比对、末端裁剪和多卡推理。需先配置 SimpleFold2 和 DISOPRED3
structppi bench pairs -i labelled.csv --fasta proteins.fa -o results/labelled \
  --model simplefold2 --model boltz-2 --model af2 --seed 11 22 33 \
  --msa-dir results/shared/msa --msa-offline --crop --disopred-dir /path/to/disopred \
  --devices 0,1 --offload-plm
```

| 选项 | 行为 |
| --- | --- |
| `--fasta proteins.fa` | 按 FASTA 标题的第一个字段匹配两列 ID。也接受目录中的 `.fa`、`.faa` 和 `.fasta` 文件，单记录文件还可按文件名去掉后缀匹配。找不到 ID 或同名 ID 对应不同序列时会在推理前报错。 |
| `--model` | 默认 `af2`，可重复指定。`all` 包含[全部六个模型](#模型与参数)。每个模型都处理全部蛋白对。 |
| `--msa` | 默认只传序列。加此参数或指定 `--msa-server` 后允许向 MSA 服务提交缺少比对的序列。各模型共享同一份比对。 |
| `--msa-dir DIR`、`--msa-offline` | 单独指定任一选项时只使用缓存。`--msa --msa-dir DIR` 允许联网补齐，`--msa-offline` 始终禁止联网检索比对。 |
| `--crop` | 等同于 `--trim-disorder`，用 [DISOPRED3](#可选的无序末端裁剪) 裁剪两条链。裁剪需要含同源序列的 MSA。可用 `--msa` 生成或用 `--msa-dir` 提供。配合 `--no-msa` 时只用缓存裁剪，模型仅接收裁剪后的序列。 |
| `--seed 11 22 33` | 每个模型运行三个种子。默认使用模型各自的种子，SimpleFold2 默认 42。主表对每项指标取各种子的中位数，逐种子原值保存在明细表。 |
| `--pae-cutoff`、`--dist-cutoff` | 调整 ipSAE 的 PAE 和距离阈值，默认各 10 Å。改阈值后重跑会复用已校验的预测。 |

### 表格输出

`-o results/labelled` 在该目录写入 `bench.tsv` 和工作文件。`-o results/scores.tsv` 直接写入指定 TSV，工作文件保存在旁边的 `results/scores.work/`。再次运行可复用匹配的预测。更换序列对、切换裁剪或模型的 MSA 模式时请使用新的结果目录。

- 主表前三列为 `protein1`、`protein2`、`label`，后续列按 `模型名_指标名` 命名，例如 `af2_iptm`、`boltz-2_ipsae`、`simplefold2_lis`。每个模型提供 `iptm`、`ptm`、`mean_plddt` 和[七项界面分数](#界面评分) `ipsae`、`pdockq`、`pdockq2`、`lis`、`clis`、`ilis`、`reactifptm`。
- 使用 `cf-af3` 的模型和 SimpleFold2 还提供 `ranking_score`、`has_clash` 和 `fraction_disordered`。SimpleFold2 额外提供 `gpde`、`complex_iplddt` 和 `complex_ipde`，并保留逐残基 PAE 文件用于界面评分。
- `bench_rows.tsv` 将输入数据行号（从 1 起，不含表头和空行）映射到唯一配对。`bench_tasks.tsv` 按配对、模型和种子列出分数、状态、预测路径、日志和失败原因。
- 缺失的指标留空。某模型任一种子失败时，该行该模型的汇总列全部留空，其他行和模型正常写入，命令返回 1。后续计算分类指标时请先检查缺失值及有效样本数。跨模型比较时建议使用各模型都成功的公共样本。

## DockQ 基准比较

`bench structure` 批量预测目录中的复合物，并用已知结构检验预测结果。每个参考文件是一个复合物，程序自动读取第一个坐标模型中的全部蛋白链，保留链的顺序和拷贝数。每个模型、每个种子对这份复合物预测一次。默认使用序列和 MSA，传入 `--no-msa` 可只用序列。随后 DockQ 将整份预测与参考结构对齐，为参考中有接触的每个链界面分别评分，并给出整个复合物的 GlobalDockQ。[DockQ](https://github.com/wallnerlab/DockQ)

在仓库目录安装基准比较依赖。推荐使用前文的 Python 3.12 环境。

```bash
python -m pip install '.[bench]'

# 批量预测目录中的所有参考复合物，默认使用 AF2
structppi bench structure -i cifs/ -o results/bench

# 同一目录可混放 .pdb、.cif 和 .mmcif。每个参考结构都运行两个模型、两个种子
structppi bench structure -i cifs/ -o results/bench-set \
  --model af2 --model simplefold2 --seed 11 22

# 单个多链文件也可直接运行。4INS 的 A、B、C、D 链一起预测
structppi bench structure -i 4INS.pdb --model boltz-2 -o results/bench-4ins
```

目录模式读取一级目录内的结构文件，扩展名忽略大小写。每个文件可以有不同的链名和链数。同一条序列在整批数据中共用一份 MSA。序列优先取自 mmCIF 聚合物记录或 PDB 的 `SEQRES`，缺少记录时使用有坐标的残基。若要评估生物学组装，请直接提供该组装的坐标文件。只想单独预测某个子复合物时，可加 `--chains A B`。仅含一条蛋白链的文件会在结果表中标出原因。[4INS 参考结构](https://www.rcsb.org/structure/4INS)

一个复合物的所有比对齐备后，就可以开始预测，无需等待其他复合物。程序从就绪的案例中筛出未完成项，按模型和待计算的种子分组。支持 `--batch` 的 CUDA 后端一次加载权重，连续处理多个复合物。批次异常退出后，程序会核对已写出的结构、链序列和置信度，只单独重试缺失或校验失败的项。[ColabFold-CUDA 批量推理说明](https://github.com/sokrypton/colabfold-cuda/blob/d136a12e8f5b71f02815318601f29fe069fb5177/af3/README.md#many-folds)

每个案例的推理结束后，DockQ 可以与后续推理并行。相同案例内的多个种子按顺序评分，独立案例最多同时处理 `--score-workers` 个。汇总文件按参考文件、模型和种子的原始顺序写入。

| 结果目录中的文件 | 用途 |
| --- | --- |
| `bench.tsv` | 每个复合物、模型、种子一行。`DockQ` 是该复合物所有参考界面的平均分（0–1），`n_interfaces` 是参与评分的界面数。`prediction` 给出整份预测的路径，`inference` 显示原生批处理、逐份运行或缓存复用。 |
| `bench_interfaces.tsv` | 每个参考界面一行，含原文件链名、匹配的模型链名、该界面的 DockQ、原生接触恢复比例 `fnat`、界面 `iRMSD` 和配体链 `LRMSD`（Å）。同一份预测的各界面使用同一个整复合物链映射。 |
| `bench_summary.tsv` | 按模型和种子报告成功数及平均 DockQ。`n_common` 和 `mean_DockQ_common` 仅使用所有模型和种子都成功评分的参考文件，便于直接比较。 |
| `msa/`、`cases/<参考文件名>/` | 整批共享的 A3M，以及每个复合物的输入序列、用于评分的 `native.cif` 和模型预测。多链序列保存在 `chains.fa`，双链输入沿用 `query.fa` 和 `target.fa`。 |
| `bench.log`、`msa.log`、`infer.log`、`dockq.log` | 总进度以及各执行阶段的参数和输出。失败条目的 `stage` 与 `reason` 可在 `bench.tsv` 查看，其他参考会继续运行。 |

已有比对可用 `--msa-dir /path/to/msa` 导入，缺少的序列按常规 MSA 流程补齐。重跑同一命令会复用匹配的 MSA 和推理结果，并用本次参考重新评分。若已有独立安装的 DockQ 2，可用 `--dockq-bin /path/to/DockQ` 指定。Python 3.13 及以上运行主项目时，请在单独的 Python 3.12 环境安装 `DockQ==2.1.3`，并通过该参数指定可执行文件。[DockQ 安装依赖](https://pypi.org/project/dockq/2.1.3/)

## 界面评分

程序按链对计算界面分数。再次评分时会检查阈值、结构、PAE、评分脚本和可选的 pLDDT 与置信度摘要。更换或移除分文件输入、缺少逐残基报告或 PyMOL 文件时，会重新计算对应的预测。更新评分脚本后，第一次评分也会重新计算。

| CSV 列 | 含义 |
| --- | --- |
| `ipsae` | 基于跨链预测对齐误差（PAE）估算界面置信度。 |
| `pdockq`、`pdockq2` | 根据界面接触和模型置信度估算对接质量。旧列名 `pdcokq` 与 `pdockq` 对应。 |
| `lis`、`clis` | LIS 汇总 PAE ≤ 12 Å 的跨链残基对。cLIS 进一步要求 Cβ 距离 ≤ 8 Å，甘氨酸使用 Cα。 |
| `ilis` | 分别对两个链方向的 LIS 和 cLIS 取平均，再计算二者的几何平均。 |
| `reactifptm` | 对 Cβ 距离 < 8 Å 的跨链接触计算基于 PAE 的 TM 分数，取两个方向的最大值。 |
| `ipsae_error` | 评分失败的原因。 |

CSV 还保留后端提供的原始置信度摘要。对旧的多链输入，CSV 汇总首个链对，逐链对报告保留全部链对。[ipSAE](https://github.com/DunbrackLab/IPSAE) · [pDockQ2](https://doi.org/10.1093/bioinformatics/btad424) · [AFM-LIS](https://github.com/flyark/AFM-LIS) · [ReactifpTM](https://doi.org/10.1093/bioinformatics/btag862)

## 常见问题

| 遇到的情况 | 下一步 |
| --- | --- |
| `doctor` 找不到 CUDA 后端 | 激活安装项目的环境，在仓库中运行 `python -m pip install .`。已有编译好的后端时，用 `--cuda-dir` 指定二进制文件所在目录。 |
| 权重下载失败或磁盘空间不足 | 用 `structppi doctor --quick --weights-dir /path/to/weights` 查看缓存位置和可用空间，在后续推理中指定同一目录。 |
| MSA 超时、认证失败或缺少 `0.a3m` | 从 `msa.log` 找到失败的序列、服务地址和错误原因。检查自建服务的凭据或切换服务，再用原结果目录重试。 |
| CUDA 后端报告显存不足 | 查看 `infer.log` 和 `nvidia-smi`。单独运行失败的模型，确认可用显存。 |
| 更新后遇到 `Legacy prediction has no recorded parameters` | 旧预测仍可用 `score` 打分。需要一份带参数记录的新预测时，在同一目录显式指定 `--seed`。 |
| `Model output already exists` | 同名预测的设置不匹配或输出不完整时，为新预测选择另一个结果目录，需要时用 `--msa-dir` 复用原比对。 |

<details>
<summary>源码构建和旧脚本兼容</summary>

- **源码构建。** 需要自行编译 CUDA 后端时，在仓库中运行 `python main.py doctor create --model af2`。旧命令 `check` 和 `creat` 仍可用。已安装的 Toolkit 可通过 `CUDA_HOME` 指定。Conda 下载返回 HTTP 503 时，`create` 会尝试 NVIDIA 主频道。如果下载仍然失败，可在频道恢复后重试。要使用先前保存的环境，将 `STRUCTPPI_ENV_DIR` 指向包含 `runtime.json` 的目录。[CUDA 后端编译说明](https://github.com/sokrypton/colabfold-cuda#install)
- **兼容入口。** `create` 仍对应 `doctor create`，`ipsae` 对应 `score`，`evaluate-screen` 对应 `bench screen`。旧的 `to-infer`、`to-proteinx`、`to-infer-pairs` 共用 `export` 实现。旧导出命令也会报告缺失比对，避免无提示地漏掉配对。
- **旧嵌入缓存。** 需要处理原有两阶段的 `.pt` 文件时，仍可运行 `esmfold2-embed`、`esmfold2-fold`。新的 Python 后端独立管理嵌入缓存。
- **历史 MSA。** 现有比对可直接按内容查找。若确需移动历史目录，可先运行 `python tools/rename_msa.py msa_out --dry-run` 预览，确认后去掉 `--dry-run`。`rename-msa` 仍然可用。
- **项目配置。** 权重来源、模型参数、MSA 服务顺序、文件名、目录布局和评分阈值统一定义在 [config.py](scripts/config.py)。
- **运行测试。** 在仓库环境中安装 pytest 后运行 `python -m pytest -q tests`。测试使用本地模拟的 MSA 服务和 CUDA 后端。

</details>
