# 0041 纯 CPU 全 Q8_0 VNNI 整数内核与按并发度自适应 MTP

2026-12-18，Windows 8945HX 32 GB，dev `354721f` 工作区。沿用路线 B：坚持全 Q8_0 权重（不启用混合精度与残差缓存，`residual=false`），关闭公共前缀缓存（`AIOS_CPU_HEADER=0`），8 线程、每层 88 槽、FP32 KV、全权重共享（`AIOS_CPU_WEIGHT_SHARE=all`）、`AIOS_CPU_JOINT=1`、短词表 MTP（`output/qwen4-mtp-q8-v1`）。

本次聚焦两项高确定性优化：
1. 在 [q8.rs](../../../../../aios-inference/src/host/q8.rs) 中实现真正 AVX-512 VNNI 整数点积内核（`AIOS_CPU_Q8_VNNI=q16` 使用 `_mm512_dpwssd_epi32` 做 Q8×Q15；`q8` 使用 `_mm512_dpbusd_epi32` 做 Q8×Q8），使用 thread-local 零堆分配缓冲与 AVX-512 向量化量化，消除 `wide_dot` 每块重复解包权重及 `N=16` 下的 ZMM 寄存器溢出。
2. 在 [joint.rs](../../../../../aios-inference/src/host/qwen4/waves/joint.rs) 中实现按并发度自适应 MTP 深度（`AIOS_CPU_WAVE_DEPTH=auto`：活跃路数 `n == 1` 时启用 1–4 步动态链，`n >= 2` 自动收敛为单步），并在 [tiles.rs](../../../../../aios-inference/src/host/qwen4/channel/guided/residual/tiles.rs) 中将全 Q8 专家从 24 次小块投影合并为 2 次完整投影。

## 一、真实权重矩阵微基准（`vnni-bench`）

[原始日志](micro.txt)。使用 `output/qwen4-q8-v1` 真实权重，8 线程测 `qkv` 与 `lm_head`，单核测 `exp_gate`（1024×2048）与 `exp_down`（2048×512）。

| 矩阵 | N | FP32 (`wide_dot`) | VNNI Q16 (`dpwssd`) | Q16 提速 | VNNI Q8 (`dpbusd`) | Q8 提速 | Q16 相对 L2 | Q8 相对 L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp_gate` | 1 | 0.138 ms | 0.061 ms | +125.7% | 0.058 ms | +138.7% | 9.71e-6 | 2.48e-3 |
| `exp_gate` | 2 | 0.205 ms | 0.142 ms | +45.0% | 0.103 ms | +99.6% | 9.81e-6 | 2.48e-3 |
| `exp_gate` | 8 | 0.483 ms | 0.382 ms | +26.6% | 0.385 ms | +25.4% | 1.01e-5 | 2.56e-3 |
| `exp_down` | 1 | 0.067 ms | 0.034 ms | +99.8% | 0.034 ms | +100.4% | 9.63e-6 | 2.54e-3 |
| `exp_down` | 16 | 0.599 ms | 0.381 ms | +57.0% | 0.463 ms | +29.5% | 1.01e-5 | 2.59e-3 |
| `qkv` | 1 | 0.158 ms | 0.076 ms | +107.1% | 0.071 ms | +121.1% | 9.96e-6 | 2.52e-3 |
| `qkv` | 8 | 0.702 ms | 0.519 ms | +35.3% | 0.507 ms | +38.6% | 1.01e-5 | 2.53e-3 |
| `lm_head` | 1 | 10.317 ms | 10.932 ms | -5.6% | 10.225 ms | +0.9% | 9.97e-6 | 2.62e-3 |
| `lm_head` | 8 | 20.478 ms | 16.924 ms | +21.0% | 20.109 ms | +1.8% | 1.10e-5 | 2.65e-3 |
| `lm_head` | 16 | 71.637 ms | 44.108 ms | +62.4% | 32.903 ms | +117.7% | 1.12e-5 | 2.77e-3 |

## 二、首版诊断（保留失败/负收益证据）

[首版构建](build.txt)、[首版摘要](frozen.txt)、[新题](../../0041-2a9b5b8262525f83.tsv)、[脚本](run.ps1)、[首版对照](comparison.json)。

首版在 `project_many` 中对每次 `q8::local_batch` 用标量循环在堆上分配 `Vec` 量化激活，而 `tiles.rs` 每个专家调用 24 次 `local_batch`，导致 8 线程下大量堆分配与锁竞争，整模型 `q16` 相对 `base` 持平或微降（1/2/4/8 路：9.06→9.07、11.65→11.21、13.17→13.21、14.90→14.52 t/s）。原日志完整保留（`base-*.txt`、`q16-*.txt`）。

## 三、v2 修复后整模型正反两轮合并对照

[v2 构建](build-v2.txt)、[v2 摘要](frozen-v2.txt)、[输入摘要](input.txt)。修复为 thread-local 零堆分配 + AVX-512 向量化量化 + 全 Q8 专家合并为 2 次调用，在同套 0041 32 题上完成正反两轮全档对照。每组内部正反两轮自比均为 0 差异。

| 宽度 | 首轮 base → q16 (t/s) | 反序 base → q16 (t/s) | 两轮合并 base → q16 (t/s) | 增幅 | 首字中位秒 | 轮间隔 P95 毫秒 | 峰值工作集 GiB |
| ---: | --- | --- | --- | ---: | --- | --- | --- |
| 1 | [9.780](v2-base-1.txt) → [10.822](v2-q16-1.txt) | [10.163](v2-repeat-base-1.txt) → [10.549](v2-repeat-q16-1.txt) | **9.968 → 10.684** | **+7.19%** | 4.76 → 4.56 | 208 → 264 | 14.21 → 14.43 |
| 2 | [11.773](v2-base-2.txt) → [12.000](v2-q16-2.txt) | [11.691](v2-repeat-base-2.txt) → [12.238](v2-repeat-q16-2.txt) | **11.732 → 12.118** | **+3.29%** | 7.01 → 6.68 | 294 → 316 | 14.36 → 14.50 |
| 4 | [13.245](v2-base-4.txt) → [14.153](v2-q16-4.txt) | [13.492](v2-repeat-base-4.txt) → [14.151](v2-repeat-q16-4.txt) | **13.368 → 14.152** | **+5.87%** | 9.13 → 8.77 | 440 → 426 | 14.56 → 14.58 |
| 8 | [14.757](v2-base-8.txt) → [15.310](v2-q16-8.txt) | [14.711](v2-repeat-base-8.txt) → [15.464](v2-repeat-q16-8.txt) | **14.734 → 15.387** | **+4.43%** | 15.54 → 14.97 | 918 → 886 | 14.99 → 15.07 |

另测单轮 `q8`（`dpbusd` Q8×Q8）：单路 [10.879 t/s](v2-q8-1.txt)（+11.24%），8 路 [15.550 t/s](v2-q8-8.txt)（+5.37%），但相对 FP32 在单路与 8 路分别有 7/8 题出现 token 差异。

**带宽墙观测**：单核微基准下专家矩阵 VNNI 提速 +100%～+125%，但整模型 8 核并行执行 8 个专家时每层需读取约 26.7 MB 权重，受双通道 DDR5-5200 物理带宽（理论 83.2 GB/s）及专家换页限制，整模型 MoE 计算段基本持平，实测提速主要来自单路动态链、注意力/词表层及零堆分配优化。

## 四、0037 固定 32 题质量回归

[质量汇总](quality.json)、[q16 原始输出](v2-qa-q16-8.txt)、[q8 原始输出](v2-qa-q8-8.txt)，对照 [0039 全 Q8 基线](../0039-cpu-joint/quality.json)：

- **`q16`（`_mm512_dpwssd_epi32`）**：**32/32 题与 0039 全 Q8_0 FP32 基线逐 token 完全一致（0 差异）**，ID 10 指令遵循无退步，24 道封闭题严格 19/24、内容 23/24（与全 Q8_0 完全一致）。
- **`q8`（`_mm512_dpbusd_epi32`）**：9/32 题与全 Q8_0 基线存在 token 差异（含 ID 10 变化），不作为无损推荐项。

## 五、回归测试与决定

[无默认特性](no-default.txt)、[便携宿主子集](portable.txt)、[原生宿主子集](native.txt)、[Node](node.txt)。

## 六、统一默认合入与 Q8_0 结项验证

[最终构建](build-final.txt)、[最终摘要](frozen-final.txt)、[最终回归（无默认特性）](final-no-default.txt)、[便携宿主](final-portable.txt)、[原生宿主](final-native.txt)、[Node](final-node.txt)。

将上述经验证无损且全档位稳定的 Q8_0 分层策略合入主引擎默认路径（[q8.rs](../../../../../aios-inference/src/host/q8.rs)、[mod.rs](../../../../../aios-inference/src/host/qwen4/mod.rs)、[waves.rs](../../../../../aios-inference/src/host/qwen4/waves.rs)、[joint.rs](../../../../../aios-inference/src/host/qwen4/waves/joint.rs)）：
- 编译开启 AVX-512 VNNI 时，`qwen4 decode` 与 `qwen4 waves` 默认启用 `AIOS_CPU_Q8_VNNI=q16`（零堆分配、0 额外磁盘）。
- `waves` 在提供 `AIOS_Q4_MTP` 时默认开启 `joint=true`、`weights=All`（跨请求 FFN 与词表共享）及 `AIOS_CPU_WAVE_DEPTH=auto`（单路及长尾收尾 1–4 步动态 MTP 链，2/4/8 路并发自动收敛单步 MTP），并打通 `AIOS_CPU_PREFIX` 公共模板缓存。

不设任何手动调优开关，仅设 `AIOS_Q4_MTP=output/qwen4-mtp-q8-v1` 与 `AIOS_CPU_HEADER=1`，在 0041 32 题上端到端实测默认配置（所有档位与 `v2-q16` 逐 token 0 差异）：

| 并发宽度 | 自动生效开关 | 解码速度 | 端到端速度 | 首字中位 (TTFT) | 轮间隔 P95 | 峰值内存 | 原始日志 |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 路 | `vnni=Q16 depth=auto joint=true prefix=16` | **10.889 t/s** | 5.762 t/s | **2.65 s** | 265 ms | 14.50 GiB | [日志](final-default-1.txt) |
| 2 路 | `vnni=Q16 depth=auto joint=true prefix=16` | **12.209 t/s** | 7.242 t/s | **4.23 s** | 316 ms | 14.56 GiB | [日志](final-default-2.txt) |
| 4 路 | `vnni=Q16 depth=auto joint=true prefix=16` | **13.926 t/s** | 8.080 t/s | **5.93 s** | **427 ms** | 14.64 GiB | [日志](final-default-4.txt) |
| 8 路（全 Q8） | `vnni=Q16 depth=auto joint=true prefix=16 residual=false` | **15.309 t/s** | 9.510 t/s | **13.27 s** | **890 ms** | 15.13 GiB | [日志](final-default-8.txt) |
| 8 路（自动部分 Q4） | `vnni=Q16 depth=auto joint=true prefix=16 residual=true cache=true` | **17.135 t/s** | **10.581 t/s** | **12.03 s** | **799 ms** | **14.34 GiB** | [日志](final-w8mix-8.txt) |

**最终自动分级默认规则（已合入主引擎）**：
- 若用户显式设置了 `AIOS_CPU_RESIDUAL_DIR`（非空且非 `off`），1/2/4/8 路均按配置执行；设 `off` 则强制关闭。
- 若未设置 `AIOS_CPU_RESIDUAL_DIR`：**1/2/4 路**自动保持**全 Q8_0 无损**（VNNI Q16 + 单路 1–4 步 / 多路 1 步自适应 MTP + 公共前缀 + 全权重共享）；**8 路及以上**自动检测匹配的本地残差缓存并切入**部分 Q4 混合精度 + 独立补偿缓存**（无匹配缓存时平滑回退全 Q8_0）。

- **结项决定**：**已采用（Q8_0 纯 CPU 工作结项）**。全 Q8_0 35B 在 32 GB 双通道 DDR5-5200 上的物理带宽与换页上限已测透，统一默认配置兼顾单路（10.89 t/s，首字 2.65 s）、2/4 路无损并发（12.21 / 13.93 t/s）与 8 路高并发承压（17.14 t/s，P95 799 ms）。后续如需进一步突破吞吐，转向 Q4 专家常驻内存（路线 A）或 GPU 混合推理（路线 C）。

