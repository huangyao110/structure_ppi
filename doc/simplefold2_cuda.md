# SimpleFold2 的 CUDA 推理与验证

日常运行用 `structppi run --model simplefold2`。StructPPI 默认选择标准 3B，`--sf-version` 可切换到 `3b-pdbonly`、`850m`、`410m` 或 `155m`。所有版本共用 ESM-C 6B、E1 600M 和独立的置信模型。Apple 在标准 3B 生成的结构上验证了置信模型。[上游固定版本与置信度说明](https://github.com/apple-aiml-research/ml-simplefold/blob/68e42288b5b29967f73e1bb71b0d34f06ce602e8/README.md#confidence-scores)

## 执行范围

- `scripts/managed_tools.py` 按 Python 版本和依赖规格管理运行环境。首次使用时加文件锁，安装和导入检查通过后写入完成标记。常规升级可以复用环境和权重。默认目录为 `~/.local/share/structppi-tools/tools/simplefold2/`，可通过 `STRUCTPPI_ENV_DIR` 改变根目录。
- `scripts/sf2_native.py` 查找 nvcc，用编译器信息和源码摘要标记构建产物。不同进程共享同一份库，临时目录内构建和加载成功后原子发布。默认缓存目录为 `~/.local/share/structppi-tools/native/`。如果缺少编译条件，自动使用原有 CUDA Graph 路径，并在日志中给出原因。
- `scripts/native/simplefold2.cu` 通过 C 接口接收连续的 GPU 张量和工作区，计算由 CUDA 与 cuBLAS 完成。该动态库不链接 Python 或 libtorch。应用仍使用 Apple 和 PyTorch 处理权重、输入、特征拼装、随机数、显存分配、置信度汇总和输出文件。
- 在支持 BF16 的 Ampere 和更新 GPU 上，原生编码器计算 ESM-C 和 E1 各层。E1 只保存查询位置的状态。两套语言模型的线性投影按上游自动混合精度使用 BF16。结构和置信模型使用 FP32 张量，默认沿用 Apple 的 `medium` 矩阵乘法设置，允许 TF32。
- 每条轨迹只计算一次固定输入的编码和所有时间步的条件投影。第一步完成维度校验并预热 cuBLAS，其余步骤重放 CUDA Graph。置信模型单独执行一次主干和置信头。内存允许时各阶段复用 GPU 权重，切换阶段时保留原有 CPU 权重映射。
- 原生多候选预测按编码、采样、置信度三个阶段处理，复用每个阶段的权重。每组最多 16 条候选，按种子数和残基数把缓存的语言模型状态控制在约 2 GiB，单条超出预算时独立处理。阶段切换耗时计入触发转移的候选，比较吞吐量时请用整批墙钟时间。
- 原生运行期间出现的错误会报告给任务，避免中途切换计算路径。`prediction.json` 记录实际检查点和计算路径。`screen` 在 `run_metadata.json` 中保留各项耗时，普通预测将其写入 `infer.log`。切换版本或路径时请使用不同的结果目录。

## 语言模型特征的复用范围

SimpleFold2 和 ESMFold2 都先计算蛋白质语言模型（PLM）特征，再用这些特征预测复合物结构。两项工作有不同的资源需求。分阶段执行便于腾出显存，命中已有特征时才会省下对应的编码计算。单个复合物的结构计算复杂度保持不变。

| 路径 | 当前复用的内容 | 范围 |
| --- | --- | --- |
| SimpleFold2 | ESM-C 特征供不同种子、结构和置信模型使用。E1 按种子抽取 MSA 上下文，得到的特征供该种子的结构和置信模型使用 | 同一批次内的同一复合物 |
| ESMFold2 默认 CUDA | `cf-ef2` 内部先运行 ESM-C，再构建结构模型输入。批处理共用已加载的模型权重 | 没有通过批处理接口传递单链特征 |
| ESMFold2 兼容路径 | 同一复合物的特征可用于多个种子 | 缓存按完整输入及配置区分 |

例如 A+B 和 A+C 两个候选仍会分别处理 A。若把所有独立编码的链按输入去重，M 条查询链与 N 条目标链全组合的编码量理论上可从 2MN 条降到 M+N 条，仍需处理 MN 个复合物。这个估算仅适用于输入和编码完全一致的情况。链的实际截取窗口、拼接方式、MSA 上下文、权重和精度均可能改变特征。目前这两种模型没有共用单链特征缓存。

## 采样计时

在源码目录用已准备的 SimpleFold2 运行环境执行下列命令。`--weights` 接受官方检查点文件或含分片索引的目录。可用 `--build-dir` 指定编译缓存。脚本只在开发和复核性能时使用。

```bash
python -m tools.benchmark_sf2_cuda --version 155m \
  --weights ~/.cache/simplefold2/simplefold2_155m --tokens 32 128 --repeats 5
python -m tools.benchmark_sf2_cuda --version 3b \
  --weights ~/.cache/simplefold2/simplefold2_3b --doctor --repeats 5
```

`--tokens` 生成指定长度的合成特征，每个 token 对应五个原子。`--doctor` 使用仓库自带的两条短链和预训练语言模型生成共享特征，不请求外部 MSA。默认种子 42，每次采样 200 步。每条路径单独预热一次，再轮换执行顺序，计时前后同步 GPU，报告五次计时的中位数。脚本检查输出有限性及随机数生成器最终状态，输出原始耗时、速度比和坐标差。

用 `--baseline-precision highest --native-precision highest` 可以关闭 TF32，单独检查全精度计算。两种精度的数值差异不能合并解读。扩散过程会累积浮点运算顺序的差异，即使种子和随机数完全相同，坐标、ipTM 和排名也可能变化。

### 3B 和 155M 采样结果

单张 NVIDIA GeForce RTX 5090，PyTorch 2.8.0+cu128。下表为 200 步采样的计时中位数，单位为秒。两个版本均在后台训练退出后测量。[原始计时和数值差异](simplefold2_cuda_results.json)

原始记录中的 `cuda_source` 保留了计时当天的源码摘要（`634fd7d8`）。随后对 CUDA 文件和 Python 调用层做了格式化，提交时的摘要为 `787537ab`。已核对 CUDA 文件去除空白后的内容和 Python 语法树，二者均与计时版本一致。

| 真实权重，自带双链共 28 个残基、199 个原子 | Apple | 原有 CUDA Graph | 原生 CUDA | 相对原有 CUDA Graph | 相对 Apple | 去中心后的坐标均方根差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | 6.123 | 2.544 | 1.483 | 1.72× | 4.13× | 0.053 Å |
| 155M | 2.303 | 0.591 | 0.189 | 3.13× | 12.20× | 0.180 Å |

两行都使用默认 `medium` 精度，三种实现共用 Apple 编码器生成的输入。3B 的原生采样比原有 CUDA Graph 每条节省约 1.06 秒，耗时减少 41.7%。坐标差是按原子减去各自结构的几何中心后，相对 Apple 输出的均方根差，未旋转叠合。它衡量实现之间的差异，无法判断预测与实验结构的吻合程度。

### 155M 合成输入与精度检查

本节测量时 GPU 与训练任务共享。相同的自带样例在共享 GPU 上测得 Apple 2.341 秒、CUDA Graph 0.778 秒、原生 CUDA 0.277 秒，相对 CUDA Graph 加速 2.81 倍。

| 输入 | 精度 | Apple | 原有 CUDA Graph | 原生 CUDA | 相对原有 CUDA Graph | 原生与 Apple 的坐标分量均方根差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 合成，32 个 token、160 个原子 | medium | 2.324 | 0.646 | 0.266 | 2.43× | 1.041 Å |
| 合成，128 个 token、640 个原子 | medium | 2.321 | 0.732 | 0.371 | 1.97× | 1.185 Å |
| 合成，32 个 token、160 个原子 | highest | 2.332 | 0.803 | 0.324 | 2.48× | 0.0003 Å |
| 合成，128 个 token、640 个原子 | highest | 2.401 | 1.321 | 0.882 | 1.50× | 0.0001 Å |

合成特征只用于考察计算耗时和数值差异。此表按坐标分量计算均方根差，未去中心或旋转。另用完整的语言模型和 155M 主干在同一个进程重复运行自带样例五次，关闭置信度计算，首次之后四次的单条总耗时中位数从 1.17 秒降至 0.465 秒。每条路径均包含一次进程启动和五次结构预测时，外部计时分别为 41.35 秒和 33.64 秒。

## 3B 完整初筛实测

测试使用 `tests/test_accelerator_acceptance.py` 中的两对短链，分别为 28 和 56 个残基。每条链使用只含自身的本地 A3M。单张 RTX 5090，种子 42，每条路径启动三个独立进程，每次都重新加载权重并预测两对，结果目录互相独立。顺序为先 CUDA Graph 后原生、先原生后 CUDA Graph、再先 CUDA Graph 后原生。计时含模型加载、两种 PLM、结构采样、置信度、文件写出及排名。权重已在本地，原生库已编译，不计外部 MSA 搜索、复筛或界面评分。

| 路径 | 三次 `screen_seconds`（秒） | 中位数 | PyTorch 记录的显存峰值 |
| --- | --- | ---: | ---: |
| 原有 CUDA Graph | 51.215、40.739、40.679 | 40.739 秒 | 25.90 GiB |
| 原生 CUDA | 28.279、28.367、28.329 | 28.329 秒 | 26.08 GiB |

完整初筛耗时减少 **30.5%**，速度为原有路径的 **1.44 倍**。两条路径都启用分阶段显存管理，原生路径还按阶段成组处理候选。这里的总收益包含采样、编码、置信度以及权重调度的变化。原生路径第一轮两个候选的 ESM-C 和 E1 计算合计约 0.25 秒，权重调入时间另计。长序列、深 MSA 和更大批量的耗时分布可能不同。

| 残基数 | CUDA Graph ipTM | 原生 CUDA ipTM | 绝对差 | 两条路径排名 |
| ---: | ---: | ---: | ---: | ---: |
| 56 | 0.722580 | 0.722119 | 0.000461 | 1 |
| 28 | 0.514473 | 0.481089 | 0.033383 | 2 |

同一路径三次排名和分数一致，两条路径选中了同一个候选。28 个残基的样例分数跨过了 0.5，使用固定阈值会给出不同的筛选结果。仅凭这两个样例无法评估召回率或筛选准确性。另用 `bench pairs` 输入这两个配对和一条重复记录，三个标签和行序保留，两次预测均成功，16 列指标均为有限值。表格的 ipTM 和原生初筛一致，绝对差小于 10⁻¹⁰。

## 全流程复核

`--sampler reference`、`--sampler cuda-graph`、`--sampler native` 是开发验证选项。指定 `native` 时编译错误会直接报告。以下命令在相同的显存管理条件下分别运行三个路径。应先准备好所有权重，再区分冷启动、重复运行和长批次。

```bash
for mode in reference cuda-graph native; do
  structppi screen -q query.fa -t targets.fa --model simplefold2 --no-msa \
    --sampler "$mode" --offload-plm --top-k 10 -o "results/$mode"
done
```

按 `screen_metrics.json` 的 `screen_seconds` 比较全流程墙钟时间，按 `screen.tsv` 关联候选并核对实际入围名单。采样计时不含网络、加载、语言模型、置信度、结构写出或界面评分。长短序列、设备、显存余量和批量大小均会影响整体收益。

`tests/test_sf2_native.py` 覆盖运行环境、版本、采样、置信头、两种编码器和完整的缩小网络。设置 `STRUCTPPI_TEST_SF2_HEAD` 指向 `confidence.safetensors` 可用正式置信头复核。完整权重准备好后，`STRUCTPPI_TEST_SF2_NATIVE=1 python -m pytest -q tests/test_accelerator_acceptance.py -k sf2_native` 对照初筛和带标签表格结果，`STRUCTPPI_TEST_DEVICES=0,1` 额外验证多卡分片。
