# 20261218 Qwen4 纯 CPU 双位置诊断

已结项。dev 354721f 工作区，接续 [0027](../../inference-sets/records/0027-qwen4-io/README.md) 的 a850a6703f9e。8945HX，8 个计算线程，直接读，88 槽，Q8_0 主矩阵与 FP32 激活，BF16 查表，全程纯 CPU，前两项关闭 MTP，后续逐项注明。目标为单路解码 100 ms/token。

在 aios-inference 设置 `$env:RUSTFLAGS='-C target-cpu=native'` 后运行 `cargo build --offline --release --features host --example qwen4`。以下从仓库根目录运行。

- PAIR-MV，`aios-inference/target/release/examples/qwen4.exe pair-bench models/qwen4-parts output/qwen4-q8-v1`，同一真实 Q8_0 矩阵分别对两个合成向量逐个投影和共享投影，预热后交替次序，逐位核对。测能省多少时间。
- PAIR-TRACE，用 0027 已有的 256 token 历史序列作教师强制回放，校验两个位置的因果状态和下一个 token。基线与双位置使用相同输入与路由，检查加入真实 MoE 后在零预测成本下能否小于 200 ms/对。命令见下文。此项不计为自由生成速度。


## PAIR-MV

[首测二进制 SHA256](bench-sha.txt) · [逐轮记录](mv.txt)。AVX-512 开启，第 0 轮预热。后续 12 轮交替 AB/BA，每轮使用相同的两个余弦向量。独立投影与双位置投影按位一致。9 层 QKV 总计平均 5.232 → 3.792 ms，40 层 MLP 混合降维 1.981 → 1.370 ms，完整输出头 23.753 → 12.436 ms。这是投影计时，未含路由、激活和预测。

## PAIR-TRACE

`node tools/qwen4-replay.cjs docs/benchmark/inference-sets/records/0027-qwen4-io/sustained.txt` 分别追加 1 和 2，每次独立进程，提示词逐个处理，首个输出后从原记录读取前一个输出作输入，断言每个位置下一 token 与历史一致。首个输出之后每两个位置计时一次，尾部落单另计。对照新版单位置与双位置，末尾单位置不纳入配对均值。

[本次 SHA256](trace-sha.txt) · [串行](trace1.txt) · [共享](trace2.txt)。首字、127 对与尾部 1 个 ID 均匹配，均值 234.928 → 173.190 ms/对，节省 26.3%。仅 AB 一次。串行日志 head_ms 只记了后一位置，不能用于分项比较，ms 为两个位置完整墙钟时间。共享验证若每轮先生成草稿，平均正确接受率为 p，额外时间为 d 毫秒，则每轮可确认 1+p 个 token。假设验证耗时不变，达到 10 token/s 需要 p ≥ 0.7319+d/100。真实拒绝路径还需恢复状态，错误草稿会改变专家命中，需另测。保留诊断入口。

## PAIR-MTP

基于 PAIR-TRACE。单独创建并校验 MTP 的 Q8_0 权重，保持主模型 88 槽，MTP 专家独立 256 槽。按 [vLLM 参考实现](https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/nvidia/mtp.py) 使用主模型最后混合之前的四路隐状态、下一个已确认 token 的嵌入、独立的一层注意力和 MoE、共用输出头。全程只执行 Rust CPU 代码。历史轨迹在每个可预测位置打分，另按单草稿验证成功跳 2 步、失败跳 1 步统计。目标是检验 73.19% 加上预测代价的门槛。仓库根目录运行下列命令。

```powershell
$exe='aios-inference/target/release/examples/qwen4.exe'
& $exe pack-mtp models/qwen4-parts output/qwen4-mtp-q8-v1
& $exe verify-mtp models/qwen4-parts output/qwen4-mtp-q8-v1
node tools/qwen4-replay.cjs docs/benchmark/inference-sets/records/0027-qwen4-io/sustained.txt mtp
```

[打包](pack.txt) · [校验](verify.txt) · [权重散列](mtp-hashes.tsv) · [打包版](pack-sha.txt) · [测试版](mtp-sha.txt) · [逐位置结果](mtp.txt)。初次构建的键名类型不匹配，转成 &str 后成功。21 项共 910858368 字节，校验通过。全词表匹配 143/255，平均预测 16.050 ms。按成功跳 2、失败跳 1 从头模拟，不筛选时 90/165。试算草稿头两名分差门槛 0、0.5、1、1.5、2、3，分别命中 90/165、86/136、84/118、78/104、73/95、65/76。分差小于门槛时只走一步。未过滤时若要达到 10，按双位置回放估算至少需 89.24% 命中。该历史输入仅作调试。

## PAIR-SPEC

沿用上述构建。模型词表按 8192 行分段统计，前 90112 个无汉字，98304 到 147455 之间每段超过 8170 个含汉字。选前 16384 和 [95000,119576) 两段做廉价草稿，分差至少 1.5 时才送两位置验证。主模型完整输出头贪心校验，拒绝后恢复循环状态、卷积和 KV。用历史题跑实际自由生成，记录接受拒绝、TTFT、逐 token 间隔、内存和结果。默认关闭。

```powershell
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
node tools/qwen4-cpu.cjs '请用四段话给中学生介绍计算机的内存、硬盘、处理器和缓存是怎样配合的。每段给一个具体例子。' 256 88
```

[版本](spec-sha.txt) · [首测](spec.txt) · [历史对照](spec-check.json)。确认 77/104，拒绝 27 次，另有 74 个单步，输出 256 个 ID 全部一致，8.127 t/s，首字 12.432 s，慢于历史 8.520。成功和拒绝的整对等待分别 44.19 和 38.07 ms，较回放 24.61 ms 高，未独立控制 SSD 状态。暂不启用。

## PAIR-PIPE

改成只猜第一位置的专家。在第一位置进入 MoE 前先按第二位置真实路由发出缺失请求，保留缓存回查。并行备份循环状态。与 PAIR-SPEC 相同命令，另关闭 AIOS_Q4_MTP 测串行回归。两个调整一起验证，不分摊各自收益。

[版本](pipe-sha.txt) · [MTP](spec-pipe.txt) · [历史对照](pipe-check.json) · [关闭 MTP](plain.txt) · [同版开关对比](plain-check.json)。77/104 接受，拒绝 27，另 74 个单步。平均接受轮等待 35.03 ms，拒绝轮 27.20 ms。256 ID 与历史和同版单步均一致，同版 8.041 → 8.555 t/s，+6.39%。与历史 8.520 相比仅多 0.4%，等待波动明显，需用独立新题对比。备份仅在第二位置前复制 PLE、卷积、循环状态，拒绝时交换回去，完整注意力删去最后的 KV。主模型贪心选择和所有已确认的输出均保留。诊断结束。
