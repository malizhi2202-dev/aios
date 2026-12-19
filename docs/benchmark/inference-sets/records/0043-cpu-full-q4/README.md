# 0043 纯 CPU 全 Q4_0（AIOS_CPU_WEIGHTS=q4）常驻内存实测

2026-12-18，Windows 8945HX 32 GB，dev `354721f` 工作区。路线 A：新增显式配置 `AIOS_CPU_WEIGHTS=q4`，强制将全部 716 个主干/专家张量与 MTP 草稿层统一打包为 Q4_0（每 32 元素 18 字节，专家总重 16.875 GiB，主缓存 `output/qwen4-q4-v1` + MTP 缓存 `output/qwen4-mtp-q4-v1`，均通过全量 SHA-256 校验，[打包](pack-q4.txt)、[校验](verify-q4.txt)、[MTP 打包](pack-mtp-q4.txt)、[MTP 校验](verify-mtp-q4.txt)）。

核心实现：
- [q8.rs](../../../../../aios-inference/src/host/q8.rs)：新增 `WeightFormat::Q4`、`pack_q4`、AVX-512 VNNI Q4_0 内核（`_mm512_dpwssd_epi32` Q4×Q15，2 行展开 + thread-local 零堆分配）与 AVX2 回退，单元测试 `q4_pack_and_kernels_match_gguf_unpack` 通过。
- [weights.rs](../../../../../aios-inference/src/host/qwen4/weights.rs)、[expert.rs](../../../../../aios-inference/src/host/qwen4/expert.rs)、[mod.rs](../../../../../aios-inference/src/host/qwen4/mod.rs)、[qwen4-cpu.cjs](../../../../../tools/qwen4-cpu.cjs)：`AIOS_CPU_WEIGHTS=q4` 强制全部张量走 Q4_0，专家缓存槽上限放开至 256 槽，复用既有默认分层 MTP（单路 1–4 步、并发 1 步）+ 公共前缀缓存 + 跨请求词表/专家合并调度。

## 一、全新未见 32 题实测（[0043 题集](../../0043-e4159283bcc62c4f.tsv)，冻结摘要 [frozen.txt](frozen.txt)）

8 线程，FP32 KV，`AIOS_CPU_WEIGHTS=q4`，`AIOS_Q4_MTP=output/qwen4-mtp-q4-v1`，`AIOS_CPU_HEADER=1`，纯 CPU 无 GPU：

| 用例 | 缓存槽 | 解码速度 | 端到端速度 | 首字中位 (TTFT) | 轮间隔 P95 | 峰值内存 | 专家未命中 / 等待 | 原始日志 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **单路 (256 槽)** | 256 | **17.355 t/s** | **10.223 t/s** | **1.17 s** | **191 ms** | 15.61 GiB | 6494 / 2133 ms | [日志](q4-256-1.txt) |
| 单路 (192 槽) | 192 | 15.613 t/s | 9.360 t/s | 1.37 s | 217 ms | 14.68 GiB | 6859 / 2222 ms | [日志](q4-192-1.txt) |
| **2 路 (192 槽)** | 192 | **19.441 t/s** | **11.899 t/s** | **2.09 s** | **184 ms** | 14.69 GiB | 6814 / 1591 ms | [日志](q4-192-2.txt) |
| **4 路 (192 槽)** | 192 | **22.370 t/s** | **13.824 t/s** | **2.76 s** | **289 ms** | 14.95 GiB | 7026 / 1188 ms | [日志](q4-192-4.txt) |
| **8 路 (192 槽)** | 192 | **23.832 t/s** | **14.760 t/s** | **8.56 s** | **530 ms** | 15.39 GiB | 6450 / 881 ms | [日志](q4-192-8.txt) |

- **256 token 连续长回答**（[long-256.txt](long-256.txt)，192 槽，无前缀）：**`13.856 t/s`**，首字 5.10 s（相对 Q8 最高纪录 9.94 t/s 提升 **+39.4%**）。

## 二、0037 固定 32 题 QA 质量回归

[qa-q4-8.txt](qa-q4-8.txt)（8 路 192 槽，解码 **23.702 t/s**）：
- 24 道封闭题严格匹配 **22/24**，内容正确 **23/24**（与全 Q8_0 内容正确率持平；ID 23 中位数题答 `1` 应为 `6`，ID 29 回答 `Two **mice** are sleeping.`）。
- 开放题 ID 10 给出多个版本后截断（与此前 Q8/Q4 混合精度一致）。

## 三、结论与对比

相对 0041/0042 全 Q8_0 结项基线（单路 10.78–10.89 / 256 长题 9.94 / 8 路全 Q8 15.31 / 8 路自动混合 17.13 t/s），强制全 Q4_0 实现跨越式提速：**单路 17.36 t/s（+60%）、首字 1.17 s（-56%）、256 长回答 13.86 t/s（+39%）、4 路 22.37 t/s、8 路 23.83 t/s**，峰值内存仅 14.7–15.6 GiB。

- **决定**：**已采用（显式配置 `AIOS_CPU_WEIGHTS=q4` 启用）**。默认仍保持 Q8_0（0042 分层默认），当配置强制设定 `AIOS_CPU_WEIGHTS=q4` 时全部张量与 MTP 统一走 Q4_0。
