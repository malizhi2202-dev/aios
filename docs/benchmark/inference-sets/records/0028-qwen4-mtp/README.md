# 0028 · Qwen4-35B-A3B 纯 CPU 单路 MTP

已结项。32 题正反两轮合计 8.264 → 10.199 t/s，+23.42%，按需启用。目标是保持原版 Q8_0 贪心输出，单路解码达到 10 token/s。接续 [0027](../0027-qwen4-io/README.md) 和 [双位置诊断](../../../records/qwen4-pair-20261218/README.md)。Windows 8945HX，32 GiB，dev 354721f 工作区，Rust 1.100.1，Node 24.15.0。使用 aios-inference 的 Qwen4 例程，CPU 8 计算线程，24 读线程，直接 I/O，88 槽，主模型 716 个 Q8_0 矩阵，FP32 激活，BF16 查表。候选另有 21 个 MTP 矩阵和独立 256 槽，分差门槛 1.5，短词表仅用于预测。两侧均无 GPU、无思考，逐题重新初始化状态，模型权重缓存跨题复用。

先在 aios-inference 设 `$env:RUSTFLAGS='-C target-cpu=native'` 运行 `cargo build --offline --release --features host --example qwen4`，回根目录复制到下文路径，冻结同一可执行文件的两种配置，SHA256 F37E976ECEB4A15DDB877A284CD1447BD84C74CEF8F9A9F8D2A685C78F732694。随后以 `node tools/New-InferenceSet.cjs` 生成 [新题](../../0028-ab2719ab4a88b21a.tsv)，v3，种子 ab2719ab4a88b21a。两个进程依次启动，无额外预热或手动清系统缓存。每次严格按文件顺序逐题提交，上限按题目 16–64。批号和工作区仅作题目元数据，未测并发、隔离服务、来宾或长上下文。

```powershell
$d='docs/benchmark/inference-sets/records/0028-qwen4-mtp'
$set='docs/benchmark/inference-sets/0028-ab2719ab4a88b21a.tsv'
$env:AIOS_QWEN4_EXE='output/q8-mtp-0028/frozen.exe'
$env:AIOS_Q4_THREADS='8'
$env:AIOS_Q4_BUFFERED=$null
$env:AIOS_CPU_NO_PIN=$null
$env:AIOS_Q4_MTP=$null
node tools/qwen4-cpu.cjs "--set=$set" 64 88 *> "$d/control.txt"
node tools/qwen4-summary.cjs $set "$d/control.txt" > "$d/control.json"
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
node tools/qwen4-cpu.cjs "--set=$set" 64 88 *> "$d/candidate.txt"
node tools/qwen4-summary.cjs $set "$d/candidate.txt" > "$d/candidate.json"
node tools/qwen4-compare.cjs "$d/control.txt" "$d/candidate.txt" > "$d/compare.json"
$env:AIOS_Q4_MTP=$null
```

只计首个输出之后的确认 token 数除以相应墙钟时间总和。含草稿、回退和主模型验证，排除加载、分词和输出转文本。成对发出时第二个 ID 的间隔记 0，第一项包含完整等待。日志 draft_ms 为产生候选时的耗时，未含命中时额外的 MTP KV 更新。专家指标只统计主模型。逐 ID 和停止原因对照不评价回答正确率。


[冻结版本、题集、来源和缓存索引摘要](hashes.json)。冻结后只改了离线汇总脚本的三项分项均值，让同批第二个 ID 以零耗时计入 MoE、输出头和读耗时的均值，避免缺字段导致空值。[汇总脚本实际摘要](summary-sha.txt)适用于两侧。可执行文件、生成器、题集、加载器和测试参数保持冻结。

[对照原始输出](control.txt) · [对照汇总](control.json)。首测 32 题输入 1136，输出 1221，2 题 EOS，后续 1189 个 token 耗时 143.38929 秒，8.29211 t/s，逐步 p95 为 156.680 ms，首字中位 4.93645 秒，峰值 14339121152 字节。程序日志确认 mtp=false、direct=true、wide=true、threads=8、cap=88。

[候选原始输出](candidate.txt) · [候选汇总](candidate.json) · [逐请求对比](compare.json)。首测 32/32 提速，20/32 超过 10，1221 个输出 ID 与停止一致。候选 10.16541 t/s，+22.59%。[按轮次拆分](rounds.json)使用 `node "$d/rounds.cjs"`。421 对接受、108 对拒绝，另有 220 次低分差和 19 次末位单步。平均每个确认 token 等待读取从 16.14 降至 10.79 ms。首测超过 10 的余量只有 1.65%，追加 0028-BA 反序复测，题集和程序不变，使用独立 reverse 目录，将候选移至对照之前。分别与对照及上次候选核对。

## 35B 沿用了哪些技术

这次运行的是 AIOS 的 [Qwen4 宿主机例程](../../../../../aios-inference/examples/qwen4/main.rs)，与 Qwen3-4B 的服务程序共用部分基础代码。[历史决策](../../../EXPERIMENTS.md)中的 FIVE、0017、0019、0021、0022、0024 对应不同路径，原数字不直接迁移。

| 以前的工作 | 在本轮的实际使用方式 | 代码证据 |
| --- | --- | --- |
| CPU 持久线程池、拓扑分核和任务分发 | 直接使用 host::Pool，8 个计算线程。复用了按核心拓扑选择亲和性的逻辑，未逐线程读取系统返回的绑核结果 | [CPU 池](../../../../../aios-inference/src/host/cpu.rs)和[调用入口](../../../../../aios-inference/src/host/qwen4/mod.rs) |
| Safetensors 解析与 GGML 行解码 | 直接调用已有的 JSON 解析器读取分片头，嵌入行调用 dequantize_row。权重索引、Q8_0 打包和大矩阵乘为 35B 例程实现 | [权重](../../../../../aios-inference/src/host/qwen4/weights.rs) |
| 4B 条件预测、预测链和验证 | 借用思路。单个原生草稿，置信度足够才做双位置验证，拒绝恢复卷积、循环状态和 KV。没有启用原来的多步预测链 | [验证](../../../../../aios-inference/src/host/qwen4/spec.rs)和[回退](../../../../../aios-inference/src/host/qwen4/model.rs) |
| 4B 跨请求共享解包和矩阵读取 | 借用思路。把同一请求的两个相邻位置合算，Q8 块读一次，对两个 FP32 向量分别累加。两个位置各自选择专家 | [双位置核](../../../../../aios-inference/src/host/q8.rs) |
| 35B 的 0027 按需读取、缓存和专家预取 | 延续每层 88 槽，第一位置在注意力前预取。第二位置在第一位置专家计算前按真路由请求最多两个额外专家。跨题保留只读权重缓存，清空会话状态 | [读线程](../../../../../aios-inference/src/host/qwen4/expert.rs)和[路由调度](../../../../../aios-inference/src/host/qwen4/model.rs) |
| 4B 专用 VNNI、16 行重排、ROUTE_MAP、FP16 或分页 KV、跨请求合批 | 本轮均未接入。日志 wide=true 表示 AVX-512 FP32 计算。上下文上限 2048 | [Q8 核](../../../../../aios-inference/src/host/q8.rs)与[状态](../../../../../aios-inference/src/host/qwen4/model.rs) |

两个开关对照只支持评估本轮 MTP、双位置和相应读调度组合的总体效果，无法分离上述每项的独立提速。

## 公共前缀和混合精度的适用范围

原 [4B Service](../../../../../aios-inference/src/service.rs#L517) 支持前缀命中。本例程直接进入 Decoder，新请求从头重建。用 `node "$d/prefix.cjs"` 离线核对首测日志中的输入 ID 和步骤墙钟时间，见[统计](prefix.json)。不含用户文本的 16 个公共模板 ID 在 32 个请求完全相同。首个请求之后重复了 496 个位置，候选用时 61.878 秒，占全部首字等待 146.533 秒的 42.23%。这是原运行的耗时归类，没有启用缓存或测量可净省的时间。复制状态、专家冷热变化等开销尚未知。公共模板到用户正文的边界需保留最后一个主干隐状态，因为 MTP 输入相对主干移一位，不能将前一题的第一个用户 token 写入共享快照。正文前缀需隔离工作区，不能自动把相同的输入片段视为共享授权。

主模型 10 层完整注意力每位置 KV 为 10 × 2 × 512 × 4 字节。本套题已提交的最长上下文 108 个位置，对应约 4.22 MiB 的 FP32 KV，改 FP16 仅少约 2.11 MiB。30 层线性注意力循环状态有 60 MiB，加上卷积历史、额外草稿层和备份需分别核算。以上只算有效数据，未计分配器容量。当前为 Q8_0 主矩阵、BF16 查表及部分小权重、FP32 计算和状态，未接 [4B 版本的 FP16 KV](../../../../AIOS-Qwen-v44.md)，也未测逐层降低专家精度或量化激活。只降 KV 精度仍可保留 Q8_0 权重，但需复测数值和质量。降低专家权重精度会改变 Q8_0 对照口径。

[4B 和 0.6B 实验](../../../../../tools/cpu-tiles/README.md)里 0.6B 的在线选核在 48/64 路快 7.61%/9.54%，单路和 8 路没有触发。旧 Q4 临时共享按 6+6 或 8+8 个位置复用解包缓冲，4B 强制共享相对按形状选核在 48/64 路慢 2.89%/5.46%。本例程每轮仅 1 或 2 个位置，采用寄存器内直接复用反量化的 Q8 权重，未测原 Q4 共享缓冲或复用旧表。

## 复测与选择

| 32 题指标 | 首轮关 | 首轮开 | 反序开 | 反序关 |
| --- | ---: | ---: | ---: | ---: |
| 后续生成 token/s | 8.292 | 10.165 | 10.233 | 8.235 |
| 首字中位秒 | 4.936 | 4.410 | 4.672 | 4.839 |
| 输出间隔 p95 毫秒 | 156.68 | 192.86 | 191.02 | 154.78 |
| 进程峰值工作集 GiB | 13.35 | 14.23 | 14.23 | 13.35 |
| 单题超过 10 的题数 | 0 | 20 | 20 | 0 |

[反序候选](reverse/candidate.txt) · [汇总](reverse/candidate.json) · [反序对照](reverse/control.txt) · [汇总](reverse/control.json) · [逐题差异](reverse/compare.json) · [两次候选一致性](reverse/repeat.json) · [分项计时](reverse/rounds.json)（rounds.cjs --reverse）。首轮和反序候选的输入、1221 个输出 ID、长度及停止原因均与各自基线相同。每轮 421/529 对验证成功，接受率 79.58%。反序 31/32 提速，题 2 从 8.3751 降至 7.5883 t/s。两轮各有 1189 个后续输出，合计 2378 个，关闭共 287.765543 秒，开启共 233.155134 秒。平均超过 10，仅适用于这套短上下文问句。实际 256 token 单题仍为 8.555。双位置的目标计算量每轮为 1297 个位置，超过确认输出数，拒绝浪费 108 个位置。成对释放造成更长的尾部等待，保留为显式选项，默认关闭。

CPU 专项检查在 aios-inference 下运行，均通过。[无默认特性](tests-core.txt) `cargo test --offline --no-default-features` 34 项，[host](tests-host.txt) `cargo test --offline --features host --example qwen4` 8 项，同命令加 `--release` 和 native RUSTFLAGS 完成 [native](tests-native.txt) 8 项。覆盖双位置逐位投影、路由同分顺序和回退。未运行 GPU 或全目标套件。下一步优先实测公共模板状态复用，分开检查草稿边界、工作区隔离和首字时间。对混合精度另设质量对照。
