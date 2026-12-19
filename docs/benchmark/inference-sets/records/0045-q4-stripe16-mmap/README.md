# 0045: Qwen4-35B-A3B 全 Q4_0 — 16 行重排 `Stripe16Q4` + 零拷贝 `mmap` + AVX-512 算子融合

## 1. 摘要与结论

- **硬件环境**：AMD Ryzen 9 8945HX（16 物理核 / 32 线程，AVX-512 VNNI），32 GB 双通道 DDR5-5200（实测持续读带宽约 47 GB/s），Windows 宿主机，**全程纯 CPU（无 GPU）**。
- **冻结二进制**：`output/q4-stripe16-v1/qwen4.exe`（SHA-256: `00C88D264D45D1A6B9B84D2AF303F6B3121AABB0F4C2364BF7005A909492795E`）。
- **未见题集**：`docs/benchmark/inference-sets/0045-0045.tsv`（二进制冻结后生成，32 题，每题 48 token 上限）。
- **权重格式**：`AIOS_CPU_WEIGHTS=q4` 全 Q4_0，经 `repack-q4-16` / `repack-mtp-q4-16` 无损原地重排为 `q4s16`（595 个主干与专家张量 + 18 个 MTP 张量，总字节数不变 19,700,315,136 B / 482,219,136 B，零额外磁盘占用）。

### 核心改动

1. **16 行重排 `Stripe16Q4` VNNI 内核**（`aios-inference/src/host/q8.rs`）：
   - 将 Q4_0 每 16 行 × 32 列（288 B，与原行主序字节数完全一致）重排为 32 B 连续 FP16 缩放因子 + 8×32 B 交错 4-bit 权重，通过 `_mm512_dpbusd_epi32` 消除横向归约，指令数/字节降低约 9×。
   - 接入 `project`、`project_many`、`mv_post`、`batch_post`、`batch_fused`，并按 16 行边界对齐多线程切分。
   - `q4-16-bench` 实测微基准：`exp_gate` +279%～+344%、`exp_down` +302%～+360%、`qkv` +121%～+256%、`lm_head` N=1 +16.2% / N=8 +110.1%。
2. **零拷贝 Windows `mmap` 专家直读**（`weights.rs`、`model.rs`、`model/schedule.rs`）：
   - 为 Q4 专家文件启用只读 `CreateFileMappingW` + `MapViewOfFile`，消除 `FILE_FLAG_NO_BUFFERING` 与缓冲读的双重缓存、内核态到用户态拷贝、`ExpertCache` 重复内存占用及 24 读线程 `mpsc` 切换。
   - 全部 128 次并发请求 `misses = 0`、`wait_ms = 0.0 ms`。
3. **AVX-512 算子向量化与动态 8/12/16 核分核**（`model.rs`、`mod.rs`）：
   - 为 `mix`（`norm`、`sigmoid`）、`conv`（`silu`）、`gate_delta`（`dot`、`sigmoid`）加入 AVX-512 向量化（Cody-Waite 5 阶 minimax `exp_ps_512`，相对误差 < 2e-7），移除 `delta()` 逐调用 `Vec<Mutex>` 堆分配。
   - Q4 强制模式默认线程：`1–2` 路 8 核（单 CCD 最低延迟）、`4` 路 12 核、`8` 路 16 核（消除读线程争用后双 CCD 16 核线性受益）。

## 2. 正式冻结未见 32 题实测（`0045-0045.tsv`）

| 并发档位 | 线程数 | 历史基线 (`Q4-SYS` / `0044`) | **本次实测 (`0045`)** | 提升 | 首字中位 TTFT | P95 间隔 | 峰值内存 | 缺失 / 等待 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1 路（单路）** | 8 | 16.98 t/s | **25.54 t/s** | **+50.4%** | 1.534 s | **118.2 ms** | 17.60 GiB | 0 / 0.0 ms |
| **2 路** | 8 | 19.51 t/s | **31.82 t/s** | **+63.1%** | 1.979 s | **109.3 ms** | 17.62 GiB | 0 / 0.0 ms |
| **4 路** | 12 | 24.18 t/s | **36.07 t/s** | **+49.2%** | 3.179 s | **175.1 ms** | 17.77 GiB | 0 / 0.0 ms |
| **8 路** | 16 | 28.20 t/s | **44.11 t/s** | **+56.4%** | 4.916 s | **293.0 ms** | 18.23 GiB | 0 / 0.0 ms |
| **256 token 持续单路** | 8 | 14.92 t/s | **20.96 t/s** | **+40.5%** | 3.344 s | — | 11.98 GiB | 0 / 0.0 ms |

## 3. 质量回归（`0037-wave37.tsv` 32 题，8 路）

- 原始日志：`qa-0037-w8.txt`
- 与 `0044-cpu-q4-turbo/best-qa-8.txt` 对照：
  - **24/32 逐 token 完全一致**。
  - 其余 8 题（ID `1, 9, 10, 11, 12, 13, 15, 26`）为 Q8 与 Q15 激活量化微小数值差异导致的标点/措辞微调（例如 ID 1 `9,4,2` → `9, 4, 2`，ID 26 `白色` → `杯子是白色的。`），**无事实退步**，封闭题保持 **22/24 严格、23/24 内容**。

## 4. 原始证据与复现命令

- 原始日志：`w1.txt`、`w2.txt`、`w4.txt`、`w8.txt`、`sustained-256.txt`、`qa-0037-w8.txt`
- 复现命令：
```powershell
$env:AIOS_QWEN4_EXE='output/q4-stripe16-v1/qwen4.exe'
$env:AIOS_CPU_WEIGHTS='q4'
$env:AIOS_CPU_JOINT='1'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q4-v1'
foreach ($w in 1,2,4,8) {
  $env:AIOS_CPU_WAVE="$w"
  node tools/qwen4-cpu.cjs --set=docs/benchmark/inference-sets/0045-0045.tsv 48 256
}
```
