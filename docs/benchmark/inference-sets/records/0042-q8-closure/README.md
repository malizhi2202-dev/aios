# 0042 Q8_0 纯 CPU 统一默认分层策略严格验收

2026-12-18，Windows 8945HX 32 GB，dev `354721f` 工作区。在最终源码定版后重新构建并冻结发布版二进制（[构建](build.txt)、[摘要](frozen.txt)），冻结后生成全新未见 32 题 [0042-3fa21ef5a210def6.tsv](../../0042-3fa21ef5a210def6.tsv)（种子 `3fa21ef5a210def6`）。

## 一、零手动调优开关全新未见 32 题验收（含显式覆盖）

不设置 `AIOS_CPU_Q8_VNNI`、`AIOS_CPU_WAVE_DEPTH`、`AIOS_CPU_JOINT`、`AIOS_CPU_CORRECTION_CACHE`、`AIOS_CPU_RESIDUAL_DIR`（仅 `AIOS_Q4_THREADS=8`、`AIOS_Q4_MTP=output/qwen4-mtp-q8-v1`、`AIOS_CPU_HEADER=1`）：

| 用例 | 自动/覆盖生效状态 | 解码速度 | 端到端速度 | 首字中位 (TTFT) | 轮间隔 P95 | 峰值内存 | 原始日志 |
|---|---|---:|---:|---:|---:|---:|---|
| `default-1`（零开关） | `residual=false vnni=Q16 depth=auto cache=false pfx=16` | **10.781 t/s** | 5.780 t/s | **2.81 s** | 322 ms | 14.52 GiB | [日志](default-1.txt) |
| `default-2`（零开关） | `residual=false vnni=Q16 depth=auto cache=false pfx=16` | **11.256 t/s** | 6.667 t/s | **3.77 s** | 363 ms | 14.56 GiB | [日志](default-2.txt) |
| `default-4`（零开关） | `residual=false vnni=Q16 depth=auto cache=false pfx=16` | **13.748 t/s** | 7.590 t/s | **6.09 s** | 508 ms | 14.63 GiB | [日志](default-4.txt) |
| **`default-8`（零开关）** | **`residual=true vnni=Q16 depth=auto cache=true pfx=16`** | **17.126 t/s** | **9.996 t/s** | **12.67 s** | **812 ms** | **14.35 GiB** | [日志](default-8.txt) |
| `override-off-8`（`RESIDUAL_DIR=off`） | `residual=false vnni=Q16 depth=auto cache=false pfx=16` | 13.973 t/s | 8.555 t/s | 14.03 s | 906 ms | 15.09 GiB | [日志](override-off-8.txt) |
| `override-on-4`（显式指定残差） | `residual=true vnni=Q16 depth=auto cache=true pfx=16` | 15.651 t/s | 8.717 t/s | 5.30 s | 401 ms | 13.90 GiB | [日志](override-on-4.txt) |

- 零开关下 8 路自动发现本地匹配残差缓存并启用独立补偿缓存，相对同题 `off` 强制全 Q8_0 提速 **+22.6%**，P95 间隔从 906 ms 降至 812 ms，峰值内存少 0.74 GiB。
- 显式设置 `AIOS_CPU_RESIDUAL_DIR=off`（8 路强制全 Q8_0）与显式指定 4 路残差目录均严格按配置生效。

## 二、256 token 连续长回答与 0037 固定 32 题质量回归

- **256 token 连续长回答**（[日志](long-256.txt)，单路默认全 Q8_0 + VNNI Q16，0 额外磁盘）：**`9.939 t/s`**，刷新该固定题全 Q8_0 历史纪录（此前最高为 0033 的 9.51 t/s 与 0034 的 9.44 t/s）。
- **0037 固定 32 题 QA 质量回归**（[quality.json](quality.json)）：
  - **4 路默认全 Q8_0**（[qa-q8-4.txt](qa-q8-4.txt)，`residual=false`）：**32/32 与 0039 全 Q8_0 FP32 基线逐 token 0 差异**（封闭严格 19/24、内容 23/24）。
  - **8 路默认自动部分 Q4**（[qa-auto-8.txt](qa-auto-8.txt)，`residual=true`，15.554 t/s）：**32/32 与 0039 混合基线逐 token 0 差异**（封闭严格 21/24、内容 23/24）。

## 三、与 0026–0040 历史单项最好对比

| 指标 | 历史单项最好（0026–0040） | 最终默认引擎（0041/0042 零开关） | 对比结论 |
|---|---:|---:|---|
| 单路综合解码 | 10.90 t/s（0034 全 Q8 + 11.25 GiB 列缓存）；11.00 t/s（0040 混合单轮） | 10.89 t/s（0041）/ 10.78 t/s（0042 未见题） | 追平全 Q8 历史最高，省 11.25 GiB 额外盘，0 质量退步 |
| 单路 256 token 持续 | 9.51 t/s（0033 全 Q8） | **9.94 t/s**（0042） | 刷新全 Q8 历史最高（+4.5%） |
| 单路首字延迟 (TTFT) | 2.41 s（0034） | 2.65 s（0041）/ 2.81 s（0042） | 基本持平（较关前缀降 ~41%） |
| 2 路并发解码 | 12.36 t/s（0040 混合，P95 410 ms）；11.73 t/s（全 Q8 历史最高） | **12.21 t/s**（0041 全 Q8，P95 **316 ms**）/ 11.26 t/s（0042） | 全 Q8 历史最高，P95 比 0040 混合快 ~94 ms |
| 4 路并发解码 | 14.43 t/s（0040 混合，P95 629 ms）；13.37 t/s（全 Q8 历史最高） | **13.93～14.15 t/s**（0041 全 Q8，P95 **427 ms**）/ 13.75 t/s（0042） | 全 Q8 历史最高，P95 比 0040 混合快 ~200 ms（显式开残差 15.65 t/s） |
| 8 路并发解码 | 16.78 t/s（0039 混合两轮，首字 14.02 s）；14.37 t/s（0040，P95 1135 ms） | **17.14 t/s**（0041）/ **17.13 t/s**（0042 未见题） | 全面刷新历史最高：解码、端到端（10.0～10.6 t/s）、首字（12.0～12.7 s）、P95（799～812 ms）均历史最佳 |
| 32 题 QA 质量 | 全 Q8 基准 / 0039 混合基准 | 4 路全 Q8 32/32 0 差异；8 路自动混合 32/32 0 差异 | 零新增退步 |

## 四、结论

- **决定**：**已采用（验收通过）**。全量编译（无默认特性 34、便携全目标 0 警告、原生宿主 36、Node 13、台账校验）与 0042 端到端未见题、覆盖开关、长回答及双档 QA 回归全部通过，Qwen4-35B-A3B Q8_0 纯 CPU 工作正式结项。
