# 0027 · Qwen4-35B-A3B Q8_0 CPU 专家读取与预取

接续 0026。验证 8945HX 单路持续生成能否从 5.247 提高到 10 token/s，检查读入时机和缓存布局改变后贪心 ID 是否逐题一致。[首测版本](hashes.json)在生成[新题](../../0027-2f2fd13227c49d0a.tsv)前冻结。构建基于 dev 354721f 与本地 Qwen4 例程，Windows x64，Rust 1.100.1，Node 24.15.0，32 GiB DDR5-5200。新题由 `node tools/New-InferenceSet.cjs` 一次生成，v3 种子 2f2fd13227c49d0a。

## 同题结论

[逐题核对](compare.json)确认 32 题共 1,248 个输出 ID 及停止原因全部一致。32 题的首字和解码均更快，合计解码提高 **57.8%**。工作集峰值增加 4.98 GiB。保留本次改动于宿主机实验例程，88 槽通过显式参数启用，默认仍为 48 槽。本次未测新程序的默认槽数或反向启动顺序，未做长期热稳定性验证。对照的是同引擎输出，未评估答案正确率。

| 项目 | [旧版](control.json) | [新版](candidate.json) |
| --- | ---: | ---: |
| 解码 token/s | 5.329 | 8.409 |
| 首字中位数 / 秒 | 7.764 | 4.911 |
| 每步 p95 / ms | 251.28 | 149.09 |
| 进程峰值工作集 / GiB | 8.38 | 13.35 |
| 专家缓存命中率 | 84.11% | 90.95% |
| 每步请求读取专家 / MiB | 162.07 | 130.92 |
| 全程 / 秒 | 491.84 | 297.74 |
| short / token/s | 5.38 | 8.52 |
| brief / token/s | 5.11 | 8.40 |
| medium / token/s | 5.35 | 8.33 |
| long / token/s | 5.47 | 8.40 |

[旧版原始记录](control.txt)和[源码差异](changes.patch)对应 0026 最终版至 0027。第 20 题每步平均等待读取约 60 ms，未确定单题延迟增大的外部原因。旧版 slow_reads_ms 含分配和串行两块读取，新版按各个读取任务取层内最大值，不能把两者之差视为 SSD 加速。

回归命令在 aios-inference 目录执行。[无默认特性](test-core.txt) `cargo test --offline --no-default-features` 34 通过。[宿主机](test-host.txt) `cargo test --offline --all-targets --features host` 69 通过、24 忽略。[原生指令集](test-native.txt) 设置 `RUSTFLAGS=-C target-cpu=native` 后 `cargo test --offline --release --features host --example qwen4` 6 通过，含向量内积逐位一致性和读取对齐。

## 首测

**未达到 10 token/s。** [候选原始记录](candidate.txt)和[逐题输出](candidate.json)中，32 题共输入 1,128 个 token，输出 1,248 个 token，全部在各自长度上限停止。扣除每题首 token，1,216 步耗时 144.611 秒，合计 **8.409 token/s**。单题范围为 5.782–9.127。第 20 题最慢，保留在统计内。首字中位数 4.911 秒，p95 为 6.403 秒，工作集峰值 13.35 GiB。总用时 297.743 秒。

每步平均 118.92 ms，p95 为 149.09 ms。MoE 43.34 ms，其中显式等待读取 10.74 ms，投递实际缺失任务和预测任务共计约 0.27 ms。注意力前估算路由另耗 6.49 ms，输出头耗时 12.12 ms。按层加总最长读取为 41.47 ms，与计算重叠，不能和这些计时相加。缓存命中率 90.95%。每步平均预测 29.34 个缺失专家，实际采用 17.22 个，额外读了 12.11 个。包含未采用部分，平均每步请求读取 130.92 MiB。

若其他耗时不变，仅消除 10.74 ms 显式等待仍需 108.18 ms/步。这个减法只用于判断优化优先级，不能充当实测。继续提速还需要减少权重遍历或把同一次读取分摊到多个经过模型验证的生成位置。

[连续生成](sustained.txt)对照 0026 的同一输入和上限，输出 256 个 ID 和停止原因[全部一致](long-check.json)。首字 11.198 → 7.971 秒，后续 255 步耗时 49.294 → 29.928 秒，5.173 → 8.520 token/s，增幅 64.7%。只做固定输入回归，不合并到新题首测。长度上限会截断回答，吞吐对照不评判答案质量。

## 条件

- 基线为 0026 最终版 `51bceef8a2d5`，每层 48 个 LRU 缓存槽，8 个计算线程，缓冲文件读取，每次缺失重新分配，AVX2 点积。上轮历史 32 题的程序为 `8d76f9560783`，使用不同题集。
- 候选为 `a850a6703f9e`，88 槽，8 个计算线程（含调用方），20 个读取线程。复用按页对齐的缓冲区，按投影并行直接读取，同步计算已缓存专家和共享专家。对 0 起算的第 2–39 层，在需要预测 token 时用注意力前的残差估算路由，从预测前 8 个中预读至多 2 个未缓存专家。正式路由始终取注意力后实际的前 8 个，未采纳的预读缓冲区回收。并行更新循环状态、融合门控、AVX-512 点积保留原有累加顺序。详见[固定题诊断](../../../records/qwen4-io-20261218/README.md)。
- 共用[716 个矩阵权重](../0026-qwen4-q8/packed-sha256.tsv)，原版 BF16 n-gram、归一化和卷积，FP32 激活、循环与 KV 状态。Q8_0 主矩阵，单流贪心，思考关闭，未启用 MTP 或 GPU。默认绑核策略，未设置 AIOS_CPU_NO_PIN 或 AIOS_Q4_BUFFERED。
- 每个进程冷启动，题目按 0–31 顺序串行，保留 LRU 权重，逐题重建状态。无额外预热，未清空系统文件缓存。原题批号与工作区只作来源信息。先候选，再单独复测 0026 的 256 token 输入，最后同一套 32 题跑基线。未测并发、长上下文、来宾或独立参考模型。组合改动包含内存预算差异，不能归因于某一项。
- 计速用所有输出扣掉每题第一个 token 的总数除以对应的生成秒数，含等待读取。首字从开始处理输入 ID 到第一个输出 ID，排除启动和分词。读取字节数按实际请求的专家大小计算，含错误预测。工作集为 Rust 进程峰值，不含系统缓存。

## 复现

冻结前在仓库根目录为上轮例程留存 control.exe，再按[引擎说明](../../../../../aios-inference/README.md#experimental-qwen4-cpu-example)构建候选。两份本地程序及基线源码位于 `output/q8-10t-a/`，程序和权重不入库。请使用新的输出目录，避免覆盖首次证据。

```powershell
$set='docs/benchmark/inference-sets/0027-2f2fd13227c49d0a.tsv'
$d="output/qwen4-io-$(Get-Date -Format yyyyMMdd-HHmmss)"
New-Item -ItemType Directory $d -ErrorAction Stop
$env:AIOS_Q4_THREADS='8'
$env:AIOS_QWEN4_EXE='output/q8-10t-a/candidate.exe'
node tools/qwen4-cpu.cjs "--set=$set" 64 88 *> "$d/candidate.txt"
node tools/qwen4-summary.cjs $set "$d/candidate.txt"
node tools/qwen4-cpu.cjs '请用四段话给中学生介绍计算机的内存、硬盘、处理器和缓存是怎样配合的。每段给一个具体例子。' 256 88 *> "$d/sustained.txt"
$env:AIOS_QWEN4_EXE='output/q8-10t-a/control.exe'
node tools/qwen4-cpu.cjs "--set=$set" 64 48 *> "$d/control.txt"
node tools/qwen4-summary.cjs $set "$d/control.txt"
node tools/qwen4-compare.cjs "$d/control.txt" "$d/candidate.txt"
node tools/qwen4-compare.cjs docs/benchmark/inference-sets/records/0026-qwen4-q8/sustained.txt "$d/sustained.txt"
Remove-Item Env:AIOS_QWEN4_EXE,Env:AIOS_Q4_THREADS
```
