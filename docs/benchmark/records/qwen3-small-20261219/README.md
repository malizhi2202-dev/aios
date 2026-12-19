# Qwen3-0.6B / 4B 纯 CPU 通用引擎优化（`QWEN3-SMALL-20261219`）

## 1. 摘要与核心改动

在 `GenericModel`（`aios-inference/src/host/generic.rs`）中完成三项通用 CPU 优化，覆盖 **Qwen3-0.6B** 和 **Qwen3-4B-Instruct-2507**（纯 CPU，8945HX，32 GB 双通道 DDR5-5200，FP16 KV，`AIOS_CPU_TILE_MODE=matrix`）：

1. **AVX-512 `rms_norm` / `rms_norm_inplace` + 线程局部缓存 RoPE**：
   - 将 `apply_rope` 中逐头逐层重复调用的 `powf` 与 `sin_cos` 改为按 `(rope_dim, base)` 缓存 `inv_freq`、按 `pos` 缓存 `(sin, cos)` 表（单 token 消除数万次超越函数计算）。
   - 用 AVX-512 向量化 `rms_norm` 与 `rms_norm_inplace`。
2. **增强单模型后缀 + 二元/一元推测解码（`generate_greedy(..., speculate=true)`）**：
   - 多 token 最长后缀匹配上限从 2 扩至 4（单 token / 二元链保留上限 2 防止误猜惩罚），100% 逐 token 无损。
3. **通用小模型无损草稿推测解码（`generate_draft_verified`）**：
   - 任意同词表小 GGUF 模型（如 `Qwen3-0.6B-Q4_K_M.gguf`）均可作为大模型（如 `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`）的草稿模型，支持自适应草稿步长与增量 KV 同步（零重复预填充），100% 逐 token 贪心无损。

## 2. 实测成绩（32 题 `0045-0045.tsv`，每题 64 token = 2,048 输出 token，全模式逐 token 100% 一致）

### Qwen3-0.6B-Q4_K_M（8 核，197 重排矩阵）

| 模式 | 前向次数 | 采纳推测数 | 总耗时 | 吞吐 | 相对变化 |
|---|---:|---:|---:|---:|---|
| 历史 `0025-06` 单路 / 8 路 | — | — | — | 94.27 / 308.24 t/s | 历史基线 |
| 本版 `greedy`（无推测） | 2,116 | 0 | 19.092 s | **107.27 t/s** | 较历史单路 **+13.8%** |
| 本版 `spec`（增强后缀+链推测） | 1,849 | 267 | 17.778 s | **115.20 t/s** | 较 `greedy` **+7.4%**，较历史 **+22.2%** |
| 本版 `concurrent_8way`（8 路） | 252 | — | 4.546 s | **450.50 t/s** | 较历史 8 路 **+46.2%** |

### Qwen3-4B-Instruct-2507-Q4_K_M（`GenericModel` 通用路径，253 重排矩阵）

| 配置与模式 | 前向次数 | 提议 / 采纳（接受率） | 总耗时 | 吞吐 | 相对同配置 `greedy` |
|---|---:|---:|---:|---:|---|
| 8 核 `greedy`（无推测） | 2,116 | — | 119.964 s | 17.07 t/s | 基线 |
| 8 核 `spec`（单模型推测） | 1,908 | — / 208 | 108.688 s | **18.84 t/s** | **+10.4%** |
| 8 核 `draft_verified`（**0.6B → 4B**，`max_draft=3`） | **1,125** | 2,420 / 991（41.0%） | 90.551 s | **22.62 t/s** | **+32.5%**（前向少 46.8%） |
| 12 核 `draft_verified`（**0.6B → 4B**，`max_draft=6`） | **1,097** | 2,752 / 1,019（37.0%） | 93.691 s | **21.86 t/s** | **+27.7%**（vs 12 核 17.12 t/s） |
| 12 核 `concurrent_8way`（8 路） | 252 | — | 23.000 s | **89.05 t/s** | 2,048/2,048 逐 token 一致 |

> 说明：`GenericModel` 为通用多架构 GGUF 引擎路径（0.6B 与 4B 均走此入口）；此前 `0025-A` 的 4B 专有 `Runtime` 路径（26.51 t/s）仍独立保留未改动。`Qwen3-0.6B` 为思维模式底座而 `Qwen3-4B-Instruct-2507` 为非思维指令版，两者分布存在一定差异（接受率 41%），但即便如此仍带来 **+32.5%** 净提速且 **2,048/2,048 逐 token 严格一致**。

## 3. 通用能力扩展：公共前缀 KV 缓存、短上下文无屏障注意力与 35B 分块预填充

1. **通用 `PagedKvCache` 公共前缀快照与恢复**（`kvcache.rs` + `generic.rs`）：零堆分配恢复共享对话模板 KV，0.6B / 4B 及草稿模型均可自动复用。
2. **高并发短上下文无屏障注意力**（`generic.rs` `forward_streams_step`，`batch >= 4 && pos < 128` 省去逐流线程池唤醒）：
   - **Qwen3-0.6B 8 路并发**：`450.50 → 497.09 t/s`（较历史 `0025-06` 308.24 t/s **+61.3%**），单路保持 **115.20 t/s**。
   - **Qwen3-4B 8 路并发（8 核）**：`84.28 → 89.19 t/s`（+5.8%）。
3. **Qwen4-35B-A3B 分块预填充（`qwen4/waves/joint.rs`）**：每路每次前向合并最多 5 个 prompt token（总计 ≤ 16 位置），权重一次读取多位置复用，**32/32 逐 token 100% 一致**：
   - **1 路首字中位 TTFT**：`1.534 s → 0.947 s`（**1.62× 提速，纯 CPU 首次破 1 秒**；日志 `qwen4-35b-w1-chunked.txt`，紧接 4B 后冷页缓存下解码 20.36 t/s）。
   - **8 路首字中位 TTFT**：`4.916 s → 4.404 s`（**1.12× 提速**，解码 42.16 t/s，P95 292.5 ms；日志 `qwen4-35b-w8-chunked.txt`）。

## 4. 零成本抽象：`PagedKvCache` FP16 AVX-512 特化快路径 + 通用 `HiddenBank`

1. **`PagedKvCache` FP16 AVX-512 F16C 特化快路径**（`kvcache.rs`：`fp16_dot4_avx512` / `fp16_axpy4_avx512`）：对所有 FP16 KV 且 `head_dim % 16 == 0` 的模型直接寄存器转码 + 4 路 FMA，消除 `decode_slice` 栈往返。
2. **通用零开销隐状态符号位近邻库 `HiddenBank`**（`generic.rs`）：适配任意 `hidden_size` / `vocab_size`，256-bit 符号位 `POPCNT` 检索（< 1 µs），在线跨请求自动学习并按相似度动态提出 1–6 步候选，100% 逐 token 贪心无损。
3. **实测成绩（`v3`，32 题 2,048 输出 token，全模式逐 token 100% 一致）**：
   - **Qwen3-0.6B（8 核，`qwen3-0.6b-v3.txt`）**：单路 `spec` 飙升至 **131.81 t/s**（较 `greedy` 102.06 **+29.2%**，较历史 `0025-06` 94.27 **+39.8%**，冲破 117.5 t/s DDR5 纯带宽墙，前向 2,116→1,557，采纳 559）；8 路 **484.11 t/s**。
   - **Qwen3-4B（12 核，`qwen3-4b-v3-t12.txt`）**：无推测 `17.46 t/s`（18.04 forwards/s；注：与 `0025-A` 专有路径的反推值 17.18 forwards/s 负载不同，不作为超越依据），冷启动 `HiddenBank` 达 **19.81 t/s**（+13.5%，零草稿模型开销），8 路 **91.54 t/s**（原 89.05 t/s）。

## 5. 原始证据与复现命令

- 原始日志：`prompts-0045.tsv`、`qwen3-0.6b.txt`、`qwen3-4b.txt`、`qwen3-4b-t8.txt`
- 复现命令：
```powershell
$env:RUSTFLAGS='-C target-cpu=native'
cargo build --manifest-path aios-inference/Cargo.toml --offline --features host --release --example guide
$env:AIOS_CPU_TILE_MODE='matrix'
& aios-inference/target/release/examples/guide.exe bench models/Qwen3-0.6B-Q4_K_M.gguf docs/benchmark/records/qwen3-small-20261219/prompts-0045.tsv 64 8
$env:AIOS_DRAFT_MAX='3'
& aios-inference/target/release/examples/guide.exe bench models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf docs/benchmark/records/qwen3-small-20261219/prompts-0045.tsv 64 8 models/Qwen3-0.6B-Q4_K_M.gguf
```
