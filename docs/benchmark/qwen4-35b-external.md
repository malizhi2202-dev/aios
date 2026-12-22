# Qwen4-35B-A3B 外部引擎生成速度

**8 GB 显存＋32 GB 内存、全 Q8、单路生成**这三项同时满足且可核对负载的外部记录，本轮未找到。下表是作者公开报告的解码速度（token/s），未经本机复现。上下文配置与实际输入长度分开记录。未披露的并发、缓存状态和统计方法均视为未知。

本机为 Ryzen 9 8945HX、RTX 5070 Laptop 8 GB、32 GB 内存。AIOS Lab 全 Q8 混合单路在 [0084 两轮合并](inference-sets/records/0084-q8-256/README.md)中，24 道短题（上限 16）为 **13.94**，8 道长答（上限 256）为 **15.37**。[0068 短题历史成绩](inference-sets/records/0068-q8-cold/README.md)为 **15.38**，题集不同。正式验收沿用[专项目标](../AIOS-Qwen4-35B-goals.md)。

## Q8 系列，大显存、多卡与统一内存

| 引擎与来源 | GPU / CPU / 内存 | 权重与负载 | 生成 token/s |
|---|---|---|---:|
| [Strata 781d7d55a，GitHub #7808](https://github.com/Niko1221/Strata/issues/7808) | RTX 2080 Ti 11 GB / 3950X / 62 GB | UD-Q8_K_XL，专家 Q8_0、稠密层 BF16，64K 上下文，MTP，standard-v1 | 54.6–56.9 |
| [llama.cpp 与个人分支](https://www.reddit.com/r/LocalLLM/comments/1ygivd3/reached_the_limit_with_qwen435ba3budq8_k_xl/) | RTX 4080 16 GB / 5700X3D / 64 GB | UD-Q8_K_XL，原版配置 262144 上下文。个人分支加入显存热点专家缓存等改动，未独立复核 | 原版约 30，分支约 49 |
| [llama.cpp Vulkan](https://www.reddit.com/r/LocalLLM/comments/1yhq2dz/help_getting_qwen4_q8_0_to_go_faster/) | RX 9060 XT 16 GB / 9900X / 48 GB | AtomicChat Uncensored 变体，Q8_0，连续输出圆周率数字 | 最高 24 |
| [llama.cpp Vulkan 三卡](https://github.com/ggml-org/llama.cpp/discussions/33740) | RX 9070 XT、WX 9100、Vega Frontier，各 16 GB | Q8_0，三卡分摊。作者另述逐层嵌入表的放置限制 | 36.7 |
| [llama-server，Strix Halo](https://www.reddit.com/r/StrixHalo/comments/1ycvq4o/qwen435b_on_the_halo_every_quant_from_q3_to_q8/) | 128 GB 统一内存 | Q8_0，57 GB 文件，MTP 接受率 0.56，热机每档仅一题 | 41.7 |

Strata 的 21.8 GB 逐层嵌入表（PLE）采用直接 I/O，专家缓存 588 槽（1.83 GiB）。作者在 llama.cpp 提供的 1,491 个固定位置上测得首选 token 有 2.3% 不同。该值描述输出差异，不能解释为准确率下降 2.3%。稠密层精度也与本机全 Q8 路线不同。

同一台 Strix Halo 的 Q6_K、Q5_K_M、Q4_K_M、Q3_K_M 分别为 42.3、45.5、45.1、46.3。每档样本只有一次，无法判断小幅差异能否复现。

## 同为 8 GB 显存＋32 GB 内存，权重为 Q3 或 Q4

| 引擎与来源 | 笔记本 GPU | 权重、草稿与负载 | 生成 token/s |
|---|---|---|---:|
| [Strata 0.1.77，#9389](https://github.com/Niko1221/Strata/issues/9389) | 4060，7945HX，CPU 和 GPU 均超频 | GSQ-RCO IQ3_XXS，DFlash2，短聊 9 个样本 | **中位 119.4**，范围 104.7–169.5 |
| [PolyStrata 0.2.20-poly.12](https://www.reddit.com/r/LocalLLaMA/comments/1ygf86y/qwen4_35b_setup_for_8gb_vram_and_32gb_systems/) | 5060，Linux | GSQ-RCO IQ3_XXS，BF16 逐层嵌入表，内置 MTP | 4K 输入 64，16K 输入 78.7，约 111K 上下文的实际任务 66.7 |
| [llama.cpp](https://www.reddit.com/r/LocalLLaMA/comments/1ycm5zt/how_to_maxspeed_qwen435ba3b_on_8gb_vram_laptop/) | 3070，Windows | UD-Q4_K_XL，配置 96K 上下文 | 32 |

Strata #9389 的专家缓存为 3,249 槽，报告命中率 88%。同报告的智能体后续轮次为 209.6（15 个样本中位数），与短聊分开看。配置名含 Q4，作者明确实际主权重是 IQ3_XXS，Q4_0 用于草稿。

### RTX 4070 Laptop 同机横测

[四款引擎横测原帖](https://www.reddit.com/r/LowEndLocalAI/comments/1yd9dx5/qwen435ba3b_running_at_60_toks_128k_ctx_on_an_8gb/)使用 RTX 4070 Laptop、Ryzen 9 7940HS、Windows 11。统一使用 Unsloth UD-Q3_K_XL，单会话、128K 上下文。右列是输入约 110K token 代码后继续生成的速度，排除提示词处理速度。

| 引擎与设置 | 短对话 | 长输入后生成 |
|---|---:|---:|
| llama.cpp，优先预填充，`--n-cpu-moe 40 -ub 2048` | 24–25 | 22–23 |
| PolyStrata poly.10，BasinKV | 50 | 51 |
| Strata 0.2.26，MTP，tail skip 6 | 42 | 39 |
| 基于 Strata 0.2.14 的个人分支，MTP，tail skip 6 | 60 | 64 |

两组 Strata 使用热缓存交替跑 4 次取中位数，其余取 2–3 次中位数。作者说明 tail skip 会损失精度。切回精确路由后，官方版为 30–33，个人分支为 52–58，未分别披露长短负载结果。

另有 [RTX 5070 Laptop 8 GB＋32 GB 用户报告](https://www.reddit.com/r/LocalLLaMA/comments/1ydlhji/what_are_you_actually_getting_with_qwen435ba3b_on/)，UD-Q4_K_S、128K 上下文、开启 MTP，约 **55–60**。原帖未指明引擎和实际输入长度，不计入引擎排名。纯 CPU 的 ToRc、RustingStrata 等记录见 [0062](inference-sets/records/0062-cpu-transfer/README.md)。

## 8 GB 显存，内存容量不同或待核实

| 来源和硬件 | 权重与负载 | 生成 token/s |
|---|---|---|
| [RTX 4060 Laptop 横测](https://gist.github.com/akynte/4f252e4a9fa3e152f7351f19c6837fb8) | 约 692 / 5,210 输入，各生成 128，三次中位数 | llama.cpp CUDA Q4_K_M 为 33.7 / 33.8，Strata Balanced 为 15.4 / 16.7，后者开 MTP 深度 3 后为 10.6 / 10.6 |
| [RTX 3070、5700X、64 GB](https://www.reddit.com/r/LocalLLM/comments/1yiqha8/running_qwen435ba3b_on_an_8gb_card_at_100_ts/) | GSQ-RCO IQ3_XXS，64K 上下文，英语 / 代码 / 非英语 | Strata 标准 107 / 97 / 92，快速 119 / 124 / 107。llama.cpp b13077 约 64，未分语言 |
| [RTX 4070 Laptop、16 GB](https://www.reddit.com/r/Qwen_AI/comments/1ycg058/im_running_qwen435ba3b_56b_total_params_w_20gb_q8/) | llama.cpp，UD-IQ2_S，Q8_0 仅指嵌入表 | 42 |

### Atomic Engine、Strata 与 llama.cpp 的七卡横测

[AtomicBot 项目报告及原始日志入口](https://github.com/AtomicBot-ai/strata-benchmarks)使用七台云主机。每次启动先冷后热，表中为同一道 HTML 游戏编程题热机生成 512 token 的速度，温度 0，关闭思考。Atomic Engine 是 PolyStrata 的分支，与 llama.cpp 使用 AD-IQ3_S。Strata 0.1.74 使用 UD-IQ3_XXS，横向差异也包含量化影响。

| GPU | Atomic Engine | Strata | llama.cpp | llama.cpp MTP 2 |
|---|---:|---:|---:|---:|
| RTX 4060 8 GB | 42 | 磁盘不足未跑 | 16 | 16 |
| RTX 4060 Ti 8 GB | 74 | 41 | 28 | 31 |
| RTX 3060 12 GB | 78 | 84 | 25 | 24 |
| RTX 4070 12 GB | 117 | 123 | 39 | 19 |
| RTX 3090 24 GB | 221 | 191 | 118 | 179 |
| RTX 4090 24 GB | 299 | 238 | 148 | 236 |
| RTX 5090 32 GB | 417 | 284 | 207 | 292 |

## 纯 CPU 的公开记录

下表展开[仓库原有 CPU 对照](../../README.md)和 [0062 调研](inference-sets/records/0062-cpu-transfer/README.md)。CPU 成绩不与显卡参与计算的结果混排。

| 引擎与来源 | 处理器 | 格式与负载 | 生成 token/s |
|---|---|---|---:|
| [ToRc 0.1.12](https://github.com/Rendeverance/ToRc/blob/main/PERFORMANCE.md) | i9-13900K，16 线程 | Q4_K_M，热机 128 输出 | 20.50 |
| [llama.cpp，ToRc 对照](https://github.com/Rendeverance/ToRc/blob/main/PERFORMANCE.md) | i9-13900K，16 线程 | Q4_K_M，短输入，128 输出 | 17.70 |
| [ToRc 0.1.16](https://github.com/Rendeverance/ToRc/blob/main/PERFORMANCE.md) | i9-13900K，16 线程 | IQ3_XXS，短输入 / 4K 输入，128 输出 | 22.60 / 29.50 |
| [ToRc 0.1.16](https://github.com/Rendeverance/ToRc/blob/main/PERFORMANCE.md) | Snapdragon X1-26-100 | Q4_K_M，快速模式，短输入，128 输出 | 25.20 |
| [RustingStrata 1.5.2](https://github.com/RustingStudio/RustingStrata/releases/tag/v1.5.2) | Ryzen 9 7945HX | IQ4_XS | 14.10 |
| [Ollama](https://www.reddit.com/r/Qwen_AI/comments/1ydda4v/qwen435ba3b_q6_k_running_at_875_toks_on_a_ryzen_7/) | Ryzen 7 3700X | Q6_K | 8.75 |
| [qw4](https://github.com/Eric-Lautanen/qw4) | Ryzen 7 8840HS，15.6 GB，12 线程 | 自定义 35.78 GB 文件，约 1.8K 上下文稳态。映射页被逐出后另测 512 上下文实际任务 | 稳态 8.2，逐出后 1–2 |

## 其他独立实现与大容量平台

| 引擎与来源 | 硬件、权重、负载 | 生成 token/s |
|---|---|---|
| [decodrs 横测](https://github.com/lingster/decodrs/blob/main/docs/model-benchmarks.md) | 单 RTX 3090，UD-IQ4_XS，单路输入 98 / 2,081 / 8,225 | llama.cpp 110.3 / 109.0 / 107.1，RustingStrata 1.6.1 为 125.4 / 118.8 / 122.0 |
| [decodrs 同一组输入](https://github.com/lingster/decodrs/blob/main/docs/model-benchmarks.md) | 同上，分别测试普通解码和 DFlash2 | 普通 155.7 / 151.4 / 151.3，DFlash2 为 257.8 / 189.7 / 169.4 |
| [Gufo](https://github.com/gufo-org/gufo/blob/main/docs/internal/models/qwen4-35b-a3b/BENCHMARKS.md) | Strix Halo，120 W，UD-Q4_K_XL，MTP，单用户 3K 输入、512 输出 | 主线 136.6，批解码改动后 146.9，按功率筛选轮次后取中位数 |
| [NInfer](https://github.com/Neroued/ninfer/blob/master/docs/performance/qwen4-35b-a3b.md) | NVFP4 路由专家，DFlash2 K=7，单请求结构化 JSONL 稳态饱和测试 | RTX 5090 为 1,288.6，DGX Spark 为 251.3，仅作特殊负载参考 |

### 仍缺的同条件数据

本轮对 vLLM、SGLang、KTransformers、ik_llama.cpp 和 X 公开帖子也检索了型号与速度，未核实 8 GB＋32 GB 全 Q8 单路记录。例如 [vLLM 项目报告](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)中的 GB200 强化学习吞吐与本机单路解码口径不同。未找到记录不代表引擎不支持。个人分支、未披露引擎的帖子和项目官方版本分别标注，不能据此统计独立开源引擎数量。

## 可在自研引擎验证的分工策略

[llama.cpp b12973 的同机对照](https://github.com/ggml-org/llama.cpp/discussions/33665)使用 RTX 5060 Laptop 8 GB、可用内存 14 GiB、32K 上下文。主权重 UD-IQ2_XXS，Engram 表 IQ4_NL，**Q8_0 指 KV 缓存**。按层卸载 10 层为 13.01，路由专家留在 CPU、其余尽量放 GPU 为 37.23，再把部分路由专家层放到 GPU 为 43.84。

建议在独立 Lab 中固定全 Q8、题集、线程和 MTP，比较现有每层 42 个热点专家与优先放置注意力投影、共享专家和词表的方案。记录显存余量、专家命中率、磁盘等待和同步耗时，逐题核对 token 与停止原因。该方案尚未在本机验证，外部加速比不能直接用于预测本机收益。
