# AIOS

**中文** · [English](README.en.md) · [35B 实测与技术演进](#gpu-first-v2) · [自研通用推理引擎](aios-inference-lab/README.md) · [纯 CPU 实测成绩](#windows-cpu-benchmarks) · [性能报告](BENCHMARK.md) · [原推理引擎](aios-inference/README.md) · [应用开发指南](docs/APP-DEVELOPMENT.md)

AIOS 是用 Rust 编写的 x86_64 操作系统原型。它把模型放进本机的操作流程，让你用一句话打开应用、查询目录或发起文件操作，写入前可以先确认。

我们希望同一套推理代码既能在内存有限的虚拟机里离线问答，也能在 Windows 上独立运行。两版 AIOS 都使用 CPU，Windows 端可以选择 CPU 或 NVIDIA GPU。

## GPU-First V2

**8 GB 显存跑 Qwen4-35B-A3B，长短混合单路 69.73 token/s，16 路合计 111.35 token/s。** 独立长答时，单路达到 **75.84**，16 路合计 **157.91 token/s**。

AIOS 自研引擎通过 DirectX 12 和 HLSL 在 GPU 上执行推理，按负载分配 CPU 辅助计算，不依赖 CUDA 或第三方推理框架。实测机器为 Ryzen 9 8945HX、32 GB 内存、RTX 5070 Laptop 8 GB。下表使用 **0448 配置 4**，全 Q4 权重、INT16 激活、FP16 KV 缓存。

| 解码吞吐（token/s） | 单路 | 2 路 | 4 路 | 8 路 | 16 路 |
|---|---:|---:|---:|---:|---:|
| **长短混合 · 16 道原题 + 4 道新题** | **69.73** | **74.17** | **92.12** | **101.71** | **111.35** |
| 历史复测 · 0374 原 16 题同批次 | 70.30 | 75.41 | 101.56 | 109.58 | 121.00 |
| 独立长答 | 75.84 | 93.53 | 121.26 | 143.28 | 157.91 |

多路取总吞吐，计时不含模型加载和输入预填充。混排的 8、16 路计入最后 4 题的独立尾批。历史复测的 160 份输出及路由与原记录一致，五档吞吐比 0374 提高 **5.29%～16.94%**。

### 哪些优化带来了提升

- **让更多专家权重留在显存里。** 0206 根据可用显存调整常驻数量，全 Q4 单路提升 10.75%，16 路提升 39.90%。
- **调整投影矩阵布局。** 0347 对混合与注意力投影做四块无损重排后，五档吞吐均有提升，增幅为 6.50%～10.05%。
- **按 GPU 压力分配辅助计算。** 0415 在独立长答中让 8 路提升 72.59%、16 路提升 107.91%，单路下降 0.18%。这项优化的收益集中在高并发。

这些百分比来自各轮内部对照，不能累加。图中从 0144 首次全 Q8 单路生成的 **5.81 token/s** 开始，分开展示精度和题组变化，收录 47 组速度记录和 20 组技术对照。

[查看高清大图](docs/benchmark/v2-history-20261228/history.png) · [逐轮成绩与测试方法](docs/benchmark/v2-history-20261228/README.md) · [下载 CSV](docs/benchmark/v2-history-20261228/speeds.csv)

[![GPU-First V2 性能演进，包含单路历史、五档并发曲线和技术收益对照](docs/benchmark/v2-history-20261228/preview.png)](docs/benchmark/v2-history-20261228/history.png)

## 自研通用推理引擎

[AIOS Lab](aios-inference-lab/README.md) 用同一个 Windows 程序运行 Qwen3 4B、0.6B 和 Qwen4 35B-A3B。三者均支持 CPU 与 DirectX 12 混合推理。两个 Qwen3 模型可选 GPU 词表投影，35B 还支持热点专家卸载。其他兼容模型可以使用模型路径和 token ID 接口。[小模型正确性验证](docs/benchmark/records/20261221-gguf-dx/README.md)和[混合推理速度](docs/benchmark/inference-sets/records/0083-gguf-dx/README.md)与下方历史纯 CPU 成绩分开记录。

## 推理性能

**同机单路全程速度**与 llama.cpp 相比，Windows CPU 高 **36.3%**，GPU Tensor 高 **100.4%**。

Qwen3-4B-Instruct-2507 Q4_K_M，单位 tok/s。单路用天空题，16 个输入 token、64 个输出 token。括号内为相对同设备 llama.cpp 的变化。

| 运行环境 | 硬件 | 单路全程 | 单路解码 | 8 路合计 | 128 路合计 |
|---|---|---:|---:|---:|---:|
| AIOS 桌面版 | 8 vCPU · 3 GiB | 16.36 | 17.02 | — | — |
| AIOS 经典版 | 8 vCPU · 3 GiB | 16.93 | 17.55 | — | — |
| Windows CPU | Ryzen 9 8945HX · 12 线程 | 21.49 (+36.3%) | 22.08 (+38.5%) | 103.65 | — |
| llama.cpp · CPU | Ryzen 9 8945HX · 12 线程 | 15.77 | 15.94 | — | — |
| Windows GPU · Packed | RTX 5070 Laptop | 90.17 (+18.9%) | 95.24 (+24.4%) | 280.89 | — |
| Windows GPU · Tensor | RTX 5070 Laptop | 151.97 (+100.4%) | 152.93 (+99.7%) | 645.54 | **2,450.22** |
| llama.cpp · CUDA | RTX 5070 Laptop | 75.85 | 76.58 | — | — |

Windows 逐项串行实测，预热后取三轮中位数。CPU 两边回答有差异，Tensor 和 llama.cpp CUDA 三轮输出逐 token 一致。全程含输入处理，排除 HTTP 传输。

[查看本轮配置、逐轮结果与计时方式](BENCHMARK.md)

## Windows CPU Benchmarks

**纯 CPU 推理复测** · [查看引擎配置与复测命令](aios-inference/README.md#windows-cpu-setup)

2026-12-19，Windows 11 x64，AMD Ryzen 9 8945HX（16 核 32 线程），32 GB 内存（系统可见 31.30 GiB）。机器配有 RTX 5070 Laptop 8 GB，本节只用 CPU。Rust 使用 release 构建和 `-C target-cpu=native`，本机启用 AVX-512 VNNI。硬件与系统对照见[测试平台](BENCHMARK.md)。以下为 Windows 宿主结果，虚拟机成绩见上表。

**读表方法**　单位为输出 token/s，多路列是所有并发请求的合计。全程吞吐计入提示处理，解码吞吐从首个 token 后开始计时。均不含启动和模型加载。横向比较时请保持题集、输出预算和计时方式一致。

### 与社区自研 CPU 引擎对比

以下列出开发者公开的 CPU 实测，重点覆盖个人或小团队从零实现的引擎。速度单位为输出 token/s。外部记录使用不同机器、题目、量化格式和计时方式，适合了解公开水平，不能视为统一条件下的严格排名。AIOS 的 0.6B 和 4B 为全程吞吐，35B 为解码吞吐，详见下方实测记录。

#### Qwen3-0.6B

| 引擎与测试 | CPU 与量化 | 线程 | 生成速度 | 比较说明 |
|---|---|---:|---:|---|
| AIOS 普通解码 | Ryzen 9 8945HX，Q4_K_M | 8 | 102.06 | 32 题 × 64 token |
| AIOS HiddenBank | Ryzen 9 8945HX，Q4_K_M | 8 | **131.81** | 32 题 × 64 token |
| llm.asm | AMD EPYC 7642，Q8_0 | 8 | 103.64 | 34-token 提示、64-token 输出，三轮均值 |
| llm.asm | AMD EPYC 7642，Q8_0 | 40 | 125.86 | 三轮均值，峰值 126.81 |
| frink | Ryzen 9 7945HX，Q8_0 | 16 核 | 63.60 | 与 llama.cpp 同机对照 |

[llm.asm 汇编引擎和完整测试数据](https://github.com/alesha-pro/llm.asm/blob/main/01-qwen3-inference/README.md) · [frink 基准数据](https://github.com/antonellof/frink/blob/main/benchmarks/RESULTS.md)

#### Qwen3-4B

| 引擎与测试 | CPU 与量化 | 线程 | 生成速度 | 比较说明 |
|---|---|---:|---:|---|
| AIOS 普通解码 | Ryzen 9 8945HX，Q4_K_M | 8 | 17.28 | 新题复测 |
| AIOS＋0.6B 草稿 | Ryzen 9 8945HX，Q4_K_M | 8 | **23.44** | 新题复测，草稿接受率 41.1% |
| Malkin | Ryzen 7 9800X3D，Q4_K_M | 8 | 23.04 | 项目自测，与 llama.cpp 同机 |
| ge | Ryzen 5 5600H，Q4_K_M | 未注明 | 11.8 | 作者 Reddit 报告，CPU 生成 |

[Malkin 测试和实现](https://github.com/kekzl/malkin/blob/main/README.md) · [ge 作者的 CPU 对比](https://www.reddit.com/r/llamacpp/comments/1xufr0i/ive_been_building_a_gguf_inference_engine_in_rust/)

#### Qwen4-35B-A3B

[独立实验引擎与复现命令](aios-inference-lab/README.md) · [三种精度的研发目标](docs/AIOS-Qwen4-35B-goals.md) · [全 Q8 的 D3D12 混合实测](docs/benchmark/inference-sets/records/0064-dx-q8/README.md) · [全 Q8 热点专家与 CPU 并行](docs/benchmark/inference-sets/records/0066-q8-hot/README.md)。下表只列纯 CPU 生成速度，GPU 分工与初始化耗时单独记录。

| 引擎与测试 | CPU 与量化 | 线程 | 生成速度 | 比较说明 |
|---|---|---:|---:|---|
| AIOS 全 Q4 长输出 | Ryzen 9 8945HX，Q4_0 | 8 | 21.34 | 单路连续生成 256 token |
| AIOS 全 Q4 短题 | Ryzen 9 8945HX，Q4_0 | 8 | **26.79** | 32 题、每题 16–64 token |
| AIOS 全 Q8 长输出 | Ryzen 9 8945HX，Q8_0 | 8 | 9.94 | 单路连续生成 256 token |
| [AIOS 独立引擎全 Q8](docs/benchmark/inference-sets/records/0063-lab-q8/README.md) | Ryzen 9 8945HX，Q8_0 | 8 | 11.23 → 11.42 | 单路 32 题 × 16，正反两轮合并，预读 1 个专家，全程约 5.53 |
| AIOS Q8 默认短题 | Ryzen 9 8945HX，Q8_0 | 8 | 10.78 | 32 题全新集，零手动调优开关 |
| [AIOS 全 Q8 并发实验](docs/benchmark/inference-sets/records/0041-cpu-q8-vnni/README.md) | Ryzen 9 8945HX，Q8_0 | 8 | **15.39** | 8 路总吞吐，两轮合并，单路 10.68 |
| AIOS Q8 自动混合精度 | Ryzen 9 8945HX，Q8_0 主体 | 8 | **17.13** | 8 路解码总吞吐，自动启用残差补偿 |
| ToRc 0.1.12 | Core i9-13900K，Q4_K_M | 16 | 20.50 | 热机结果，128-token 回复 |
| ToRc 0.1.16 | Snapdragon X1-26-100，Q4_K_M | 8 核 | 25.20 | CPU 快速模式，短提示，128-token 回复 |
| ToRc 0.1.16 | Core i9-13900K，IQ3_XXS | 16 | 22.60 / 29.50 | 短提示 / 4K 输入，128-token 回复 |
| llama.cpp（ToRc 同机对照） | Core i9-13900K，Q4_K_M | 16 | 17.70 | 短提示，128-token 回复 |
| [Ollama 社区报告](https://www.reddit.com/r/Qwen_AI/comments/1ydda4v/qwen435ba3b_q6_k_running_at_875_toks_on_a_ryzen_7/) | Ryzen 7 3700X，Q6_K | 未注明 | 8.75 | 作者报告纯 CPU |
| RustingStrata | Ryzen 9 7945HX，IQ4_XS | — | 14.10 | 项目发布说明中的 CPU 结果 |

[ToRc 性能报告及其测试口径](https://github.com/Rendeverance/ToRc/blob/main/PERFORMANCE.md) · [RustingStrata 发布说明](https://github.com/RustingStudio/RustingStrata/releases/tag/v1.5.2)

**目前能否称为最快**　Q4 和 Q8 分开看。AIOS 全 Q4 短题为 26.79 t/s，ToRc 的 29.50 t/s 使用 IQ3_XXS 和 4K 输入。两者的量化、提示长度和硬件均不同。0041-VNNI 全 Q8 两轮合并单路 10.68 t/s，8 路合计 15.39 t/s。0042 默认短题单路 10.78 t/s，连续 256-token 长回答为 9.94 t/s。另有 8 路自动混合精度总吞吐 17.13 t/s。已查到的 ToRc 35B 对照是 Q4_K_M 或 IQ3_XXS，RustingStrata 对照是 IQ4_XS，不能直接证明 AIOS Q8 单路最快。目前更准确的表述是 AIOS 在这些公开 CPU 结果中处于有竞争力的水平，尚无同机、同量化、同题集复测来确认绝对最快。

**复现提醒**　公开数据由各项目作者报告，未在 AIOS 的 8945HX 机器上统一复跑。35B 的 Q4、Q8 结果已分别列出。Q8 默认单路与 8 路自动混合精度采用不同模式，不能把 17.13 当作单路速度。llm.asm 的 0.6B 使用 Q8_0，AIOS 使用 Q4_K_M。ToRc 35B 的对照采用 Q4_K_M 或 IQ3_XXS，和 AIOS 的两种格式均不完全相同。评估绝对排名时应在同机固定模型文件、量化、提示、输出长度、线程数和常驻条件后复测。

### Qwen3 通用引擎，32 题 × 64 token

| 模型与测试 | 线程 | 普通单路 | 单模型预测 | 0.6B 草稿单路 | 8 路批量 |
|---|---:|---:|---:|---:|---:|
| [0.6B V3](docs/benchmark/records/qwen3-small-20261219/qwen3-0.6b-v3.txt) | 8 | 102.06 | **131.81** | — | **484.11** |
| [4B V3 原记录](docs/benchmark/records/qwen3-small-20261219/qwen3-4b-v3-draft.txt) | 8 | 17.57 | 19.42 | 23.57 | 87.47 |
| [4B V3 同题复跑](docs/benchmark/inference-sets/records/0056-v3-replay/original.txt) | 8 | 17.33 | 19.44 | **23.51** | **85.14** |
| [4B V3 全新题](docs/benchmark/inference-sets/records/0056-v3-replay/fresh.txt) | 8 | 17.28 | 19.57 | 23.44 | 84.27 |
| [4B V3 无草稿](docs/benchmark/records/qwen3-small-20261219/qwen3-4b-v3-t12.txt) | 12 | 17.46 | 19.81 | — | 91.54 |

这里使用 `GenericModel`、Q4_K_M GGUF、矩阵重排、FP16 分页 KV 缓存和公共模板复用。单模型预测使用 HiddenBank 提议候选。4B 草稿模式由 0.6B 每次提出最多 3 个 token，4B 逐个验证。8 路批量只用目标模型。两次 [0056 复测](docs/benchmark/inference-sets/records/0056-v3-replay/README.md) 均通过与本次贪心输出的逐 token 校验。表内每行来自一次运行，单路和并发是分开计时的全程吞吐。

另有 [4B 专用 Runtime 实验 0025-A](tools/cpu-tiles/README.md)。12 线程、逐层选核、无 0.6B 草稿，在另一组混合负载上单路 **26.51**、4 路 **69.76**、8 路 **108.61**。固定天空题的 [27.199 t/s](tools/sky-replay/README.md) 后续同程序复跑为 22.215，仅作历史参考。

### Qwen4-35B-A3B，混合长度与并发

| 配置与证据 | 线程（按并发档） | 单路解码 | 2 路解码 | 4 路解码 | 8 路解码 | 单路首字 |
|---|---|---:|---:|---:|---:|---:|
| [0042 Q8 默认，8 路自动混合精度](docs/benchmark/inference-sets/records/0042-q8-closure/README.md) | 均为 8 | 10.78 | 11.26 | 13.75 | 17.13 | 2.81 s |
| [0045 全 Q4 历史原题](docs/benchmark/inference-sets/records/0045-q4-stripe16-mmap/README.md) | 8 / 8 / 12 / 16 | 25.54 | 31.82 | 36.07 | 44.11 | 1.534 s |
| [0050 原程序换新题](docs/benchmark/inference-sets/records/0050-accept/summary.md) | 8 / 8 / 12 / 16 | 25.38 | 27.72 | 33.79 | 36.32 | 1.589 s |
| 0050 新程序，恢复逐位置预填充 | 8 / 8 / 12 / 16 | 26.12 | 27.94 | 30.54 | 38.02 | 1.563 s |
| 0050 新程序，默认分块预填充 | 8 / 8 / 12 / 16 | **26.79** | 26.25 | 33.13 | **40.48** | **0.782 s** |

全 Q4 路径采用 Stripe16 权重重排、mmap 映射专家、VNNI 和原生 MTP 动态预测。只有 0050 的三行共用同一批 32 题，每题 16–64 token，按正反序各测一次。默认分块降低了单路首字等待，2 路和 4 路解码比同题原程序低 5.3% 和 2.0%。另测单路连续生成 256 token，原程序、恢复版、默认版分别为 20.82、21.92、21.34 t/s。[命令与逐题核对](docs/benchmark/inference-sets/records/0050-accept/README.md)

### 常驻进程，32 题 × 16 token

每个配置先预热一轮，保留模型和线程池，再跑相同输入两轮。表中为两轮合并值。Qwen3 与 Qwen4 使用不同题集。

| 模型与计时方式 | 单路 | 2 路 | 4 路 | 8 路 |
|---|---:|---:|---:|---:|
| [0.6B 全程，重复题](docs/benchmark/inference-sets/records/0054-gguf-resident/README.md) | 256.90 | 99.32 | 161.16 | 273.61 |
| [4B 全程，单路带草稿](docs/benchmark/inference-sets/records/0054-gguf-resident/README.md) | 20.66 | 14.24 | 25.98 | 43.56 |
| [35B 全 Q4 解码](docs/benchmark/inference-sets/records/0053-resident/README.md) | 24.53 | 29.80 | 40.25 | **48.65** |
| 35B 全 Q4 全程 | 11.34 | 14.30 | 16.43 | **19.76** |
| 35B 首字中位数（两轮均值） | 0.784 s | 1.234 s | 2.424 s | 4.042 s |

- **0.6B / 4B**　固定 8 线程。重复题可复用预测历史。[0055 预热后首次遇到新题](docs/benchmark/inference-sets/records/0055-gguf-fresh/README.md)时，单路分别为 **176.04 / 19.44 t/s**。采样时两款模型权重页均已驻留，4B 额外预读的单路变化只有 20.65 → 20.66。
- **35B**　对应 8 / 8 / 12 / 16 线程。另一次[单路预读对照 0052](docs/benchmark/inference-sets/records/0052-resident/README.md)在另一套短题上测得 26.03 → 27.31 t/s，预读另耗 11.58 秒。Q4 核心与 MTP 约 18.80 GiB，另有 38.15 GiB 的 BF16 N-gram 表按需读取。32 GB 机器无法容纳全部权重。预读不锁页，采样结果仅表示当时的驻留情况。

### 如何选择配置

| 需求 | 建议起点 | 同条件实测依据 |
|---|---|---|
| 4B 单人问答 | 8 线程，0.6B 草稿，最多 3 步 | [0056 新题](docs/benchmark/inference-sets/records/0056-v3-replay/fresh.txt)普通单路 17.28，草稿 23.44 t/s，接受率 41.1% |
| 35B 缩短首字等待 | 分块预填充，固定模板可单独开启 `AIOS_CPU_HEADER=1` | [0046 正反序测试](docs/benchmark/inference-sets/records/0046-cache/README.md)模板复用使首字时间缩短 32%–39%，解码没有稳定改善 |
| 35B 多请求批处理 | 全 Q4、mmap、8 路、16 线程 | 0053 短题全程 19.76 t/s，单路 11.34 t/s。首字等待也从 0.784 秒增至 4.042 秒 |
| 35B 专家权重读取 | 保留 `AIOS_Q4_MMAP=1` | [0048](docs/benchmark/inference-sets/records/0048-cache/README.md)改用 192 槽 LRU 后出现 9,446 次缺失、15/32 题输出变化，总耗时没有缩短 |

历史原程序与新版开关的区别见 [0049 恢复范围](docs/benchmark/inference-sets/records/0049-prefill/README.md)。[0051 隔离验证](docs/benchmark/inference-sets/records/0051-isolation/README.md)中切换 35B 预填充模式后，4B 和 0.6B 各自 256/256 个输出 token 一致。

**复现入口**　[构建、模型文件与参数](aios-inference/README.md#windows-cpu-setup) · [全部实验台账](docs/benchmark/EXPERIMENTS.md)

## 两种使用方式

**[桌面版](docs/AIOS-Desktop-C-quickstart.md)**　从任务栏打开资源管理器、任务管理器和设置，再创建一个名为“资料”的文件夹。  [查看动图](docs/benchmark/desktop.gif)

![AIOS 桌面版操作演示](docs/benchmark/desktop.gif)

**[经典版](aios-terminal/README.md)**　启动后直接问答。按 Ctrl+Space 切换拼音，Enter 发送，Esc 中断。全量模型已在 3 GiB 内存的虚拟机中运行。  [查看动图](docs/benchmark/classic.gif)

![AIOS 经典版拼音和英文问答](docs/benchmark/classic.gif)

## 做了哪些优化

- **Windows CPU**　复用线程池，按批量分配核心。本轮使用 AVX-512 VNNI、16 行权重重排和推测解码。
- **GPU**　合并 QKV 投影，使用 INT8 Tensor Core 和 CUDA Graphs 减少重复提交。
- **内存**　按页管理 KV 缓存，只在同一工作区内复用匹配的前缀。经典版省去桌面和运行期文件系统。

## 让模型调用你的应用

[应用开发指南](docs/APP-DEVELOPMENT.md)用一个文本倒序工具演示如何声明能力、签名打包、注册工具和校验权限。示例在主机模拟模型调用，接入桌面需要添加授权与路由。

```powershell
cargo run --locked --manifest-path desktop-c/Cargo.toml --example reverse
```

## 在 Windows 上直接问答

安装 Rust，把模型放在 `models/`，从仓库根目录运行。将命令末尾的 `cpu` 换成 `tensor` 可使用 NVIDIA GPU。

```powershell
$env:RUSTFLAGS='-C target-cpu=native'
$env:AIOS_CPU_THREADS='12'
cargo run --release --manifest-path aios-inference/Cargo.toml --features host --example ask -- ./models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf cpu --stats
```

**[Windows CPU 原生终端截图](docs/benchmark/windows-cpu.png)**

![Windows CPU 原生问答](docs/benchmark/windows-cpu.png)

**[Windows GPU 原生终端截图](docs/benchmark/windows-gpu.png)**

![Windows GPU 原生问答](docs/benchmark/windows-gpu.png)

[桌面版启动指南](docs/AIOS-Desktop-C-quickstart.md) · [经典版构建与启动](aios-terminal/README.md) · [系统操作测试](desktop-c/tests/dialog_suite/README.md)
