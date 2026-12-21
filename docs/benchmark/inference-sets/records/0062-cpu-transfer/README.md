# 0062 Qwen4-35B-A3B 纯 CPU 计算与访存实验

2026-12-20，基于 9337812 加 0061 工作区，同一台 Ryzen 9 8945HX 和 32 GiB DDR5-5200。关闭 CUDA 和 Direct3D。对比 Q8、现有 Q8/Q4 加残差和 Stripe16 全 Q4。借鉴 0061 的分组选词、0048 的专家映射和外部引擎的草稿验证。用同一原生 release，区分精度和输入输出长度，检验逐 token 等价性、解码与全程速度。预计大于 RAM 的全 Q8 对映射页置换敏感。构建命令为 `cargo build --manifest-path aios-inference/Cargo.toml --offline --locked --release --features host --example qwen4 --target-dir output/35-cpu62`，RUSTFLAGS 为 -C target-cpu=native。

## 实测与决定

本轮在拆分引擎之前运行。旧程序含 0059 可选模块，实测禁用 GPU，不能据此证明新引擎已消除构建依赖。引擎增量及迁移校验见 [0063](../0063-lab-q8/README.md)。原有源码已经恢复。实验入口见 [run.cjs](run.cjs)、[check.cjs](check.cjs)、[摘要](freeze.csv) 和[新题](../../0062-transfer62.tsv)，每个标签对应同名原始 txt，首行是实际开关和参数。根目录执行 `node docs/benchmark/inference-sets/records/0062-cpu-transfer/run.cjs q8-b-short-a q8-v-short-a`，复测须换未用的尾缀。旧产物目录为 output/35-cpu62。

单进程单路，8 线程，VNNI Q16、MTP 动态深度、FP32 KV、16 token 公共前缀、chunked，预加载关闭。全 Q8 与混合用 88 槽，全 Q4 映射 256 槽。混合显式指定 output/cpu-0037/residual，30 层启用残差策略，草稿与词表 Q8。每次另启进程，未清操作系统文件缓存。生成速度为首 token 之后的总数除以对应总时间，全程含输入与首字、不含进程初始化。以下 32 题每题上限 16。相同精度下逐题输入、生成 token 和停止原因全部相同。

| 纯 CPU | 基线生成 → 向量选词（token/s） | 全程（token/s） | 决定 |
|---|---:|---:|---|
| [全 Q8](q8-short.json) | 9.95 → 10.79 | 5.07 → 5.36 | 首轮 +8.4%，需独立复核 |
| [Q8＋Q4](mix-short.json) | 11.74 → 11.49 | 5.97 → 5.71 | 不默认启用 |
| [全 Q4](q4-short.json) | 22.09 → 24.89，26.51 → 19.46 | 11.91 → 13.54，14.72 → 10.11 | 波动大，不能确认改善 |

- [全 Q8](q8-quick.json) 和 [混合](mix-quick.json) 前四题，固定向量选词后加映射，分别从 9.41 降至 4.41、10.31 降至 6.25。映射先测，工作集分别升至 20.78 和 21.05 GiB，未控制系统缓存，无法单独归因于磁盘。未推广。
- [全 Q4 前四题](q4-quick.json) 原门槛 1.5 放宽到 0，尝试 31 → 41，接受仍为 26。32 题向量版放宽后 24.89 → 23.11，未推广。[两题 128 上限](q4-replies.json) 正反复测向量组 23.74、21.01，对照 17.78、23.58，放宽门槛一轮 21.37。各子集仅用于诊断。
- [ToRc](https://github.com/Rendeverance/ToRc/blob/main/PERFORMANCE.md) 的 i9-13900K 纯 CPU 短提示 Q4_K_M 为 20.5，IQ3_XXS 的 29.5 来自 4K 输入。[RustingStrata](https://github.com/RustingStudio/RustingStrata/releases/tag/v1.5.2) 报告 7945HX、IQ4_XS 14.1。[qw4](https://github.com/Eric-Lautanen/qw4) 的 8840HS 约 8.2，模型和量化有别。[社区 Q6_K](https://www.reddit.com/r/Qwen_AI/comments/1ydda4v/qwen435ba3b_q6_k_running_at_875_toks_on_a_ryzen_7/) 报告 3700X 纯 CPU 8.75。未从 X 检索到满足相同口径的可靠 Q8 数据。只作背景，不能据此确定排名。
- 本轮未验收跨精度质量、多路、长上下文和来宾。所有实验开关仅在独立引擎中保留。
