# 0026 · Qwen4-35B-A3B 纯 CPU 首次测量

**目标 22 token/s，未达标。** [32 题首测原始记录](first.txt) 含 1,145 个输入 token、1,226 个输出 token。扣除每题首个输出后，1,194 步共 227.557 秒，合计 **5.247 token/s**。单题范围 4.151–5.793。首字中位数 8.42 秒，p95 为 10.49 秒。总进程用时 494.90 秒，峰值工作集 8.38 GiB。31 题触及长度上限，1 题自然结束。详见[逐题输出和统计](summary.json)。

| 原始分组 | 题数 | 首字中位秒数 | 后续步数 | token/s |
| --- | ---: | ---: | ---: | ---: |
| short | 8 | 6.08 | 296 | 5.341 |
| brief | 8 | 7.47 | 258 | 4.995 |
| medium | 8 | 8.71 | 328 | 5.306 |
| long | 8 | 10.04 | 312 | 5.317 |

每步平均 190.58 ms，p95 为 251.06 ms。MoE 占 110.93 ms，其中按层累计的最长读取时间均值为 79.09 ms。专家缓存命中率 83.83%，每步平均缺 51.75 个专家，请求读取 164.96 MiB。输出头另用 12.74 ms。目标预算只有 45.45 ms，即使大幅减少同步读取，仍需优化其他计算。下一轮优先复用专家缓冲，分开测内存分配和文件读取，再对照预测预取、批量验证与 MTP，逐题核对输出。

首测后加入缓存校验、配置检查、流式输出、门控函数提取及测试，另存[最终构建摘要](final-hashes.json)。[补充连续生成](sustained.txt) 使用最终版单独启动，输入 50 token，首字 11.20 秒，输出 256 token 到上限，后续 255 步耗时 49.294 秒，**5.173 token/s**。不合并两次成绩。

## 测量范围

基于 dev 354721f，Windows x64 宿主，Ryzen 9 8945HX，16 核 32 线程，2 × 16 GiB DDR5-5200。检查时系统可用约 15.7 GiB。rustc 1.100.1，Node 24.15.0，Rust release，target-cpu=native，8 个 CPU 工作线程（含主线程），无 GPU。每层缓存最近使用的 48 个路由专家，合计最多 5.9766 GiB。每个请求独立建立循环状态和 KV，权重缓存跨题保留，文件系统缓存未清空。无 MTP，无答案或提示词复用。

[题集](../../0026-d8b299dce35893f7.tsv) 由 `node tools/New-InferenceSet.cjs` 在首测二进制构建完成后产生。v3 种子 d8b299dce35893f7。按题号顺序单路执行，沿用原题输出上限和场景，批号、工作区只保留作来源信息。未测并发、隔离、取消、来宾或长上下文。使用原版 tiktoken.model，自写 BPE，单轮用户消息，推理强度 off，贪心生成。对照 [Transformers 参考实现](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py) 核对算子。未做逐 token 参考引擎对齐或独立问答质量验收。

- 首字从 Rust 开始处理输入 ID 计至首个输出 ID，不含进程、加载、Node 分词及显示。
- 生成速度用所有题的后续 token 总数除以对应总生成时间，排除每题首 token 和输入处理。包含同步读取、缓存查找和计算。p95 按位置采样，分组按原题 style。
- 每个 `pos` 记录一次前向。`next=0` 在输入未结束时是占位符。`slow_reads_ms` 按层取八路分配缓冲与读取耗时的最大值后累加，与 MoE 时间有重叠。请求文件字节数包括可能由 Windows 文件缓存满足的部分。没有直接测量物理 SSD 流量。进程峰值工作集不含系统文件缓存。

## 首次失败和修正

最终版重跑了[流式原题](stream.txt)并[重新读取并校验全部 716 份缓存文件](verify.txt)。在 `aios-inference/` 运行 `cargo test --offline --no-default-features`，[34 项通过](test-core.txt)。运行 `cargo test --offline --all-targets --features host`，[68 项通过、24 项忽略](test-host.txt)，含 5 项新增的分块格式、向量点积、门控、分组归一化与卷积测试。

旧 4B 入口执行 `aios-inference/target/release/examples/cpu.exe models/qwen4-parts/model-00001-of-00033.safetensors` 返回 `wrong model length`。保留该入口的校验。独立例程首次使用 SiLU 作为线性注意力输出门，裸输入 [1+1=](smoke.txt) 和对话 [1+1等于几？](chat1.txt) 均生成乱码。[层级跟踪](trace.txt) 和[稠密层 BF16 排查](bf.txt) 记录了失败。改用 text_config.output_gate_type 指定的 sigmoid 后，[裸输入](smoke2.txt) 的首 token 为 17（数字 2），[相同对话](chat2.txt) 答出 2。以上诊断均不计入成绩。

## 复现

按[引擎说明](../../../../../aios-inference/README.md#experimental-qwen4-cpu-example)构建和准备缓存。原始 BF16 分片保留。量化了文本主干矩阵、专家、词嵌入和输出头，归一化、卷积和按行读取的 n-gram 用原始 BF16。未转换视觉、MTP 和 2048 token 以内无需筛选的索引器。输出为每 32 个权重含 FP16 比例和 32 个有符号字节的独立张量文件。见[转换日志](pack.txt)、[全部 716 个张量摘要](packed-sha256.tsv)及[首测版本](hashes.json)。

```powershell
$set='docs/benchmark/inference-sets/0026-d8b299dce35893f7.tsv'
$out="output/qwen4-replay-$(Get-Date -Format yyyyMMdd-HHmmss).txt"
node tools/qwen4-cpu.cjs "--set=$set" 64 48 *> $out
node tools/qwen4-summary.cjs $set $out
node tools/qwen4-cpu.cjs '请用四段话给中学生介绍计算机的内存、硬盘、处理器和缓存是怎样配合的。每段给一个具体例子。' 256 48
```

## 带宽约束

每个生成位置的矩阵数据量可由缓存文件直接核算。路由专家 34,225,520,640 × 8/256 字节，常用稠密矩阵 1,883,214,848 字节，PLE 投影 22,282,240 字节，输出头 540,344,320 字节，合计约 3.52 GB。按每步完整遍历、一次只确认一个 token 计算，22 token/s 对应每秒约 77.34 GB 的逻辑权重访问，另外还有循环状态、KV 和工作缓冲。此值只描述当前算法的访存量，无法代替实测内存带宽或证明硬件速度上限。
