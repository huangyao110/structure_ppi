# structppi

给定两条蛋白质序列，`structppi` 可以生成或复用多序列比对（MSA），在本地 GPU 上预测复合物结构，并计算链间界面评分。一次运行使用一个结果目录，同一对链可以用多个模型和随机种子重复预测。

[快速开始](#快速开始) · [升级](#更新已安装的包) · [模型与随机种子](#模型与参数) · [结果与日志](#结果与日志) · [分步运行](#分步运行) · [DockQ 基准比较](#dockq-基准比较) · [可选的无序末端裁剪](#可选的无序末端裁剪) · [界面评分](#界面评分) · [常见问题](#常见问题)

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

两份 FASTA 若分别有 2 和 3 条记录，预览会显示 6 个候选、36 次预测。实际执行的 `run` 每次接收一对链，支持一次运行多个模型和种子。

### 更新已安装的包

在安装 structppi 的 Conda 环境中运行 `structppi update`，会把当前环境里的软件包升级到 GitHub `main` 的最新提交。升级后用 `structppi --version` 查看安装版本。

`0.7.1` 支持跨结果目录复用 MSA，并在兼容的后端上合并多种子推理。推理与评分可以同时运行。资源有限时，参见[控制批量推理和并发评分](#控制批量推理和并发评分)。

```bash
conda activate structppi
structppi update
structppi --version
```

**从 0.5.0 升级并使用基准比较。** 先执行上面的 `structppi update`。看到 0.7.0 或更高版本后，在推荐的 Python 3.12 环境中运行以下命令安装基准比较依赖。后续用同一条命令即可一起更新软件包和这些依赖。

```bash
structppi update --with-bench
structppi bench --help
```

如果旧版提示「未知子命令: update」，先通过 pip 完成首次升级。此后即可使用 `structppi update`。

```bash
python -m pip install --upgrade "git+https://github.com/huangyao110/structure_ppi.git@main"
```

`python main.py update` 也会升级当前 Python 环境中的软件包，随后可直接用 `structppi` 运行新版。若继续通过本地源码 `python main.py` 运行，请在克隆目录执行 `git pull --ff-only origin main` 同步源码。

## SimpleFold2 初筛

`screen` 对两个 FASTA 的记录做笛卡尔积，使用 Apple SimpleFold2 预测每对链的结构和 ipTM。默认使用 Apple 的 3B 检查点和种子 42。可以传入 `--msa-dir` 复用已有的本地 A3M，缺少的链使用单序列推理。Apple 的置信模型以 3B 的结构训练和验证。使用小模型时，先在自己的阳性和阴性对照上测量入围召回率。权重按 Apple 的科研许可提供。[SimpleFold2 文档](https://github.com/apple-aiml-research/ml-simplefold#confidence-scores) · [模型许可](https://github.com/apple-aiml-research/ml-simplefold/blob/main/LICENSE_MODEL)

在独立的 Python 3.12 环境中安装 Apple 后端。现有 StructPPI 环境可以继续运行筛选和下游模型。默认 3B、置信模型和两个语言模型的公开权重文件共约 54 GB，首次运行前请为缓存预留空间。

```bash
conda create -n simplefold2 python=3.12 pip
conda run -n simplefold2 python -m pip install \
  'simplefold2 @ git+https://github.com/apple-aiml-research/ml-simplefold.git@68e42288b5b29967f73e1bb71b0d34f06ce602e8'
export SIMPLEFOLD2_PYTHON="$(conda run -n simplefold2 python -c 'import sys; print(sys.executable)')"

structppi screen -q queries.fa -t targets.fa --result-dir results/screen \
  --top-k 10 --af-model af2 --offload-plm
```

`screen.tsv` 记录所有候选的 ipTM、排名、结构路径和失败原因。指定 `--top-k` 后，程序会在 `selected/` 写出入围配对的双链 FASTA。指定 `--af-model` 后，调用现有 `run`，结果写入 `selected/<pair>/af/`。所有候选都成功评分后才会提交下游推理。初筛阶段使用本地 MSA 或单序列，下游 `run` 按原有配置获取缺失的 MSA。

默认 `--sampler cuda-graph` 保留 Apple 的权重、扩散步数和数值精度，在同一候选的采样步中复用 CUDA Graph，并从 CPU 调度分支，避免逐步读取 GPU 标量。用 `--sampler reference` 与 Apple 原版采样器对照，每次使用新的结果目录。上游 `run_metadata.json` 记录每对链的 `sample_s`、`confidence_s` 和峰值 GPU 显存。冷启动还包含 Triton 编译和权重加载，比较吞吐时应分别记录。显存受限时可用 `--offload-plm`，代价是额外的 CPU/GPU 权重传输。

CUDA Graph 路径运行在 Apple 的 PyTorch 后端。现有 `cf-ef2` 的语言模型接口聚合 37 个状态，Apple 的 SimpleFold2 使用 81 个 ESM-C 状态和单独的 E1 分支。移植为独立 C++/CUDA 可执行文件需要适配语言模型接口、权重、结构主干及置信模型。[LocalFold ESMFold2 接口](https://github.com/sokrypton/colabfold-cuda/blob/d136a12e8f5b71f02815318601f29fe069fb5177/ef2/src/shim.cuh) · [Apple 语言模型维度](https://github.com/apple-aiml-research/ml-simplefold/blob/68e42288b5b29967f73e1bb71b0d34f06ce602e8/simplefold2/model/plm/dims.py)

## 单机多 GPU 推理

`infer`、`run`、`bench` 和 `screen` 接受 `--devices`。编号从当前作业可见设备的 0 开始。例如作业环境设置 `CUDA_VISIBLE_DEVICES=5,3` 时，`--devices 0,1` 分别分派到卡 5 和卡 3。省略此参数沿用原来的单卡执行方式。

```bash
# 两张卡分担模型和种子，已有的单卡结果可继续复用
structppi run -q query.fa -t target.fa -o results/pair \
  --model af2 --model boltz-2 --seed 11 22 33 44 --devices 0,1

# 四张卡分担参考复合物，MSA 就绪后即可开始推理
structppi bench -i references/ -o results/bench --model esmfold2 --devices 0,1,2,3

# 每卡一个 SimpleFold2 副本，全部候选按 ipTM 排序后复筛前 20 对
structppi screen -q queries.fa -t targets.fa -o results/screen4 \
  --devices 0,1,2,3 --top-k 20 --af-model boltz-2 --offload-plm
```

默认每个任务独占一张卡。若单个长复合物需要跨卡，可给 Boltz-2、Mol-1 或 ESMFold2 指定 `--devices 0,1 --gpus-per-fold 2`。四张卡加 `--gpus-per-fold 2` 会形成两个互不重叠的双卡组。每个跨卡预测单独调用支持 `--gpus=N` 的原生后端。分片宽度写入预测元数据，比较不同宽度时请使用不同结果目录。

在 `screen` 中，`--gpus-per-fold` 仅作用于 AF-like 复筛。初筛按双链总长度的平方均衡分片，每个副本只加载一次 predictor。多分片的查询、日志及 Apple 元数据在 `simplefold2/shard_*/`。开启 `--offload-plm` 时会按估算的主机可用内存限制副本数，也可用 `--screen-workers N` 设置上限。复筛共用 `--msa-cpu` 和 `--score-workers` 的并发预算。

可选的 `--gpu-profile /data/structppi/gpu-history.jsonl` 在原生推理期间记录卡组、长度和 MSA 深度区间、模型参数、批次墙钟时间和显存样本。后续运行使用同一文件，可按历史耗时和可用显存选择卡组。显存由 `nvidia-smi` 对后端进程和子进程抽样，短时峰值可能漏采。初筛的耗时及显存可查 Apple 的 `run_metadata.json`。[调度设计与性能验收](doc/multi_gpu_inference.md)

## 模型与参数

`--model` 选择模型，可以重复指定。`--model all` 会运行表中的五个模型。下表是项目显式传入的默认参数，其余设置由 CUDA 后端和检查点决定。

| 模型参数 | 检查点 | CUDA 后端 | 默认种子 | 其他默认参数 |
| --- | --- | --- | ---: | --- |
| `af2` | `model_1_multimer_v3`（AlphaFold-Multimer v3） | `cf-af2` | 0 | 3 次 recycle，最多 512 个 MSA 聚类中心、1024 条额外序列 |
| `boltz-2` | `boltz2` | `cf-af3` | 42 | 3 次 recycle，200 个扩散步，每个种子 1 个样本 |
| `opendde-v2` | `opendde_v2` | `cf-af3` | 42 | 3 次 recycle，200 个扩散步，每个种子 1 个样本 |
| `mol-1` | `mol1` | `cf-af3` | 42 | 3 次 recycle，200 个扩散步，每个种子 1 个样本 |
| `esmfold2` | `ef2`（ESM-C 6B） | `cf-ef2` | 0 | 主干运行 4 遍，扩散调度为 200 步 |

模型版本、权重来源和默认推理参数集中在 `scripts/config.py` 的 `MODELS` 中。每个模型使用各自上游发布的权重和许可。[项目配置](scripts/config.py) · [上游权重说明](https://github.com/sokrypton/colabfold-cuda#weights-and-their-terms) · [AlphaFold 参数许可](https://github.com/google-deepmind/alphafold#model-parameters)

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
| `--seed-batch-size N` | `run`、`infer`、`bench` | 每个模型每次最多合并 8 个待计算的种子。设为 1 可逐种子运行。 |
| `--score-workers N` | `run`、`score`、`ipsae`、`bench` | 同时最多运行 4 个评分进程。`bench` 按参考文件并发，其他命令按预测目录并发。长序列或可用内存较少时可以先设为 1。 |
| `--batch-size N` | `bench` | 原生批处理每次最多合并 16 个复合物。配合 `--seed-batch-size`，两项都设为 1 可逐项运行。 |

程序先检查缓存，再根据本机后端支持的参数合并任务。Boltz-2、OpenDDE-v2 和 Mol-1 使用 `cf-af3` 的独立种子样本，ESMFold2 通过 `cf-ef2` 的批次文件逐行指定种子。当前 AF2 仍逐种子运行。每个种子的目录、模型参数和报告格式保持不变。后端不支持合并或缺少某份输出时，程序会单独运行相应任务。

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

## 分步运行

需要单独准备 MSA、更换模型或重算评分时，可以分别运行三个阶段。以下三条命令与快速开始中的 `run` 使用相同的输入和目录。

```bash
structppi msa -i query.fa target.fa --result-dir results/pair-ab
structppi infer -q query.fa -t target.fa --model af2 --result-dir results/pair-ab
structppi score --result-dir results/pair-ab
```

**准备多条序列的 MSA。** `msa -i` 接受一个或多个 FASTA、CSV 或目录。目录仅读取一级目录下的 `.fa`、`.faa`、`.fasta` 和 `.csv`，CSV 的序列列名为 `sequence` 或 `seq`。程序按序列内容去重，同一条序列只需生成一份比对。`run` 和 `infer` 的 `-q`、`-t` 则各读取一条链，每对链使用自己的推理结果目录。

**跨结果目录复用 MSA。** 假设 `inputs/` 中包含 `query.fa` 和 `target.fa`，可以先为整个目录准备比对，再为其中一对链运行推理。

```bash
structppi msa -i inputs/ --result-dir results/shared
structppi run -q inputs/query.fa -t inputs/target.fa --model af2 \
  --msa-dir results/shared/msa --result-dir results/new-pair
```

`run`、`msa` 和 `bench` 优先使用结果目录的比对，再从 `--msa-dir` 指定的共享目录复制缺项。程序会校验 `0.a3m` 的首条序列，索引缺失或过期时仍可按内容查找。未命中的序列会提交到 MSA 服务，所得比对只写入本次输出目录。共享目录保持只读。启用裁剪时，裁剪和推理使用同一份本地比对。

若希望完全离线地使用已有比对，改用 `infer --msa-dir` 并提前备好权重。该命令要求两条链都命中缓存，缺少时会报错。要直接用两条查询序列推理，可单独指定输出目录，例如 `structppi infer -q query.fa -t target.fa --model af2 -o results/sequence-only/infer`。

**调整评分阈值。** 在已有结果目录运行 `structppi score --result-dir results/pair-ab --pae-cutoff 8 --dist-cutoff 10` 即可重新打分。两项阈值的默认值均为 10 Å。`scores.csv` 汇总本次评分，详细报告按阈值分别保存。已有 Boltz 或兼容布局的预测可用 `structppi ipsae -i /path/to/predictions -o results/scores.csv` 评分。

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

## DockQ 基准比较

`bench` 批量预测目录中的复合物，并用已知结构检验预测结果。每个参考文件是一个复合物，程序自动读取第一个坐标模型中的全部蛋白链，保留链的顺序和拷贝数。每个模型、每个种子对这份复合物预测一次。推理只使用序列和 MSA。随后 DockQ 将整份预测与参考结构对齐，为参考中有接触的每个链界面分别评分，并给出整个复合物的 GlobalDockQ。[DockQ](https://github.com/wallnerlab/DockQ)

在仓库目录安装基准比较依赖。推荐使用前文的 Python 3.12 环境。

```bash
python -m pip install '.[bench]'

# 批量预测目录中的所有参考复合物，默认使用 AF2
structppi bench -i cifs/ -o results/bench

# 同一目录可混放 .pdb、.cif 和 .mmcif。每个参考结构都运行两个模型、两个种子
structppi bench -i cifs/ -o results/bench-set \
  --model af2 --model boltz-2 --seed 11 22

# 单个多链文件也可直接运行。4INS 的 A、B、C、D 链一起预测
structppi bench -i 4INS.pdb --model boltz-2 -o results/bench-4ins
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
<summary>源码构建、独立 Python ESMFold2 和开发工具</summary>

- **源码构建。** 需要自行编译 CUDA 后端时，在仓库中运行 `python main.py create --model af2`。旧命令 `check` 和 `creat` 仍可用。已安装的 Toolkit 可通过 `CUDA_HOME` 指定。Conda 下载返回 HTTP 503 时，`create` 会尝试 NVIDIA 主频道。如果下载仍然失败，可在频道恢复后重试。要使用先前保存的环境，将 `STRUCTPPI_ENV_DIR` 指向包含 `runtime.json` 的目录。[CUDA 后端编译说明](https://github.com/sokrypton/colabfold-cuda#install)
- **独立 Python ESMFold2。** 常规的 `--model esmfold2` 使用 CUDA 后端。需要调用两阶段命令 `esmfold2-embed` 和 `esmfold2-fold` 时，在 Python 3.12 环境的仓库目录运行 `python -m pip install '.[esm-python]'`，再用 `structppi doctor --quick --with-esm-python` 验证。以后可用 `structppi update --with-esm-python` 升级。[Biohub ESM 安装说明](https://github.com/Biohub/esm#installation-of-esm-package)
- 两阶段命令在加载模型前先检查缓存。新缓存的 `.cache-key` 文件记录输入、参数的摘要以及输出文件大小与修改时间。输入或设置改变时，请使用新目录或显式指定 `--overwrite`。旧缓存没有参数记录，程序会提示并沿用已有的非空文件。任一案例失败时，程序会继续处理其余案例，最终返回非零退出码。
- **输入转换。** `to-infer` 和 `to-proteinx` 可将多条 query 和 target 按全组合生成推理输入，`to-infer-pairs` 按配对表生成输入，`rename-msa` 用于整理已有比对目录。各命令的参数可用 `structppi <命令> --help` 查看。
- **项目配置。** 权重来源、模型参数、MSA 服务顺序、文件名、目录布局和评分阈值统一定义在 [config.py](scripts/config.py)。
- **运行测试。** 在仓库环境中安装 pytest 后运行 `python -m pytest -q tests`。测试使用本地模拟的 MSA 服务和 CUDA 后端。

</details>
