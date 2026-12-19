# 0029 · 通用 CPU 主引擎和小导引

实验保留。接续 [0028](../0028-qwen4-mtp/README.md) 和[合并调试](../../../records/cpu-common-20261218/README.md)。dev 354721f 工作区，Windows 8945HX 32 GiB，CPU 单路。8 个计算线程和 24 个直接 I/O 读线程，主模型每层 88 槽，MTP 权重独立缓存。沿用相同 Q8_0 主矩阵、FP32 激活与 KV、BF16 查表、非思考模式、贪心解码。无 GPU。以 0028 旧程序 f37e976eceb4 为对照，主库 4aa7d0e1a4d8 与 35B 导引 acb65b02effd 在出题前冻结。构建命令与独立校准输入见调试记录。之后运行 node tools/New-InferenceSet.cjs 生成 [v3 新题](../../0029-135e4c238868142b.tsv)，种子 135e4c238868142b。依次启动主库、旧版，之后单独回归 256 token。无预热，未清除系统文件缓存，进程间不共享模型状态。

每题一次只处理一个请求，按题号顺序，批号仅为题集来源标记，16–64 个输出。候选允许跨题共享公共模板的前 15 个位置，校验整个 16 token 头，MTP 需要 1 个前视 ID，不捕获用户正文。目标为后续生成达到 10.5 和 15 t/s。首字后确认 ID 数除以对应墙钟秒数，草稿、拒绝和回退时间全部计入。导引只影响草稿，最终输出仍由完整主模型选择。比较组合效果，无法把全部差值归因于导引。未测并发、来宾、外部答案正确率及长上下文。

```powershell
$d='docs/benchmark/inference-sets/records/0029-cpu-common'
$set='docs/benchmark/inference-sets/0029-135e4c238868142b.tsv'
$env:AIOS_Q4_BUFFERED=$null
$env:AIOS_CPU_NO_PIN=$null
$env:AIOS_Q4_THREADS='8'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_CPU_GUIDE='output/common-cpu-v1/guide.bin'
$env:AIOS_CPU_HEADER='1'
$env:AIOS_CPU_PACK_DRAFT='1'
$env:AIOS_CPU_ADAPT='1'
$env:AIOS_CPU_KV='fp32'
$env:AIOS_CPU_TILE_MODE='matrix'
$env:AIOS_CPU_EXPERT_MIB='11220'
$env:AIOS_QWEN4_EXE='output/common-cpu-v1/merged.exe'

node tools/qwen4-cpu.cjs "--set=$set" 64 88 *> "$d/candidate.txt"
node tools/qwen4-summary.cjs $set "$d/candidate.txt" > "$d/candidate.json"
$env:AIOS_QWEN4_EXE='output/q8-mtp-0028/frozen.exe'
$env:AIOS_CPU_GUIDE=$null
$env:AIOS_CPU_HEADER=$null
$env:AIOS_CPU_ADAPT=$null
$env:AIOS_CPU_PACK_DRAFT=$null
$env:AIOS_CPU_TILE_MODE=$null
$env:AIOS_CPU_EXPERT_MIB=$null

node tools/qwen4-cpu.cjs "--set=$set" 64 88 *> "$d/control.txt"
node tools/qwen4-summary.cjs $set "$d/control.txt" > "$d/control.json"
node tools/qwen4-compare.cjs "$d/control.txt" "$d/candidate.txt" > "$d/compare.json"
# 重新设置上面的主库配置后运行
node tools/qwen4-cpu.cjs '请用四段话给中学生介绍计算机的内存、硬盘、处理器和缓存是怎样配合的。每段给一个具体例子。' 256 88 *> "$d/sustained.txt"
node tools/qwen4-compare.cjs docs/benchmark/records/qwen4-pair-20261218/spec-pipe.txt "$d/sustained.txt" > "$d/long-check.json"
```


[主库初测](candidate.txt)和[汇总](candidate.json)。输入 1140，输出 1225，1193 个首字后 ID 共 131.74765 秒，9.055 t/s。小导引有 276 次可供选择的预测，46 次送验、30 次接受。包含原生 MTP 合计 547 次送验、433 次接受。公共模板命中 31 × 15 个位置。238 个矩阵/形状键累计完成 2543 次计时选择，最后 46 个选择备选线程数。峰值工作集 15454203904 字节。逐题最低 7.000，最高 10.587。每步时间 110.43 ms、显式读等待 20.12 ms。按其他部分耗时不变推算，即使显式等待全消除也约 11.07 t/s，15 t/s 还需要降低至少 23.64 ms 的其他开销。本项只是分项预算估算。

## 对照与决定

[旧版原始](control.txt) · [汇总](control.json) · [逐题比较](compare.json) · [固定长题](sustained.txt) · [长题比较](long-check.json)

| 32 题串行 | 0028 旧程序 | 0029 合并程序 |
| --- | ---: | ---: |
| 后续生成 t/s | 10.190 | 9.055 |
| 首字中位秒数 | 4.686 | 3.234 |
| 首字 P95 秒数 | 6.445 | 5.340 |
| 总墙钟秒数 | 272.854 | 235.150 |
| 每确认 ID 显式等待 ms | 12.219 | 20.123 |
| 每确认 ID 专家读 MiB | 120.70 | 115.50 |
| 总草稿接受/送验 | 436/532 | 433/547 |

32 题 1225 个 ID 全相同。合并版首字中位下降 31%，总耗时下降 13.8%，后续生成退步 11.14%，仅 3 题解码更快。等待差 7.90 ms，占每步增加 12.30 ms 的约 64%，读取量却减少，单一顺序不能区分磁盘状态、缓存访问序列与各算法的作用。固定 256 输出与历史 0028 同 ID，255 步从 8.555 到 9.425 t/s，跨时段单题仅作回归。两档目标均未达到。保留独立开关，禁止把整套作为默认提速方案。后续在相同预算下检查层间缓存分配。

## 0029-HEADER 回归排查

保留出题前冻结的 0029 主程序和 88 槽，沿用原生 MTP 和 FP32 状态，只打开新增的公共模板复用，去掉小导引、草稿预重排、动态阈值和矩阵调度。用同轮输入和原对照排查能否保留首字效果并恢复解码，无法隔离四个开关的独立贡献。补跑在长题诊断后，可能有存储状态偏差。

```powershell
$d='docs/benchmark/inference-sets/records/0029-cpu-common'
$set='docs/benchmark/inference-sets/0029-135e4c238868142b.tsv'
$env:AIOS_Q4_BUFFERED=$null
$env:AIOS_CPU_NO_PIN=$null
$env:AIOS_Q4_THREADS='8'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_CPU_GUIDE='output/common-cpu-v1/guide.bin'
$env:AIOS_CPU_HEADER='1'
$env:AIOS_CPU_PACK_DRAFT='1'
$env:AIOS_CPU_ADAPT='1'
$env:AIOS_CPU_KV='fp32'
$env:AIOS_CPU_TILE_MODE='matrix'
$env:AIOS_CPU_EXPERT_MIB='11220'
$env:AIOS_QWEN4_EXE='output/common-cpu-v1/merged.exe'
$env:AIOS_CPU_GUIDE=$null
$env:AIOS_CPU_ADAPT=$null
$env:AIOS_CPU_PACK_DRAFT=$null
$env:AIOS_CPU_TILE_MODE=$null
node tools/qwen4-cpu.cjs "--set=$set" 64 88 *> "$d/header.txt"
if($LASTEXITCODE){Get-Content "$d/header.txt" -Tail 5;exit 1}
node tools/qwen4-summary.cjs $set "$d/header.txt" > "$d/header.json"
node tools/qwen4-compare.cjs "$d/control.txt" "$d/header.txt" > "$d/header-check.json"
Get-Content "$d/header.json" -First 39;Get-Content "$d/header-check.json" -First 16
```

[模板复测日志](header.txt) · [汇总](header.json) · [逐题比较](header-check.json)。32 题首字都更早，中位 2.759 秒，P95 4.691 秒。整轮 209.069 秒，较旧版下降 23.38%。1225 个输出 ID 和停止原因一致，首字后 1193 个 ID 用 117.62348 秒，10.143 t/s，比旧版低 0.47%，14 题更快。显式等待 10.218 ms，峰值工作集 15364218880 字节。草稿仍为 436/532。保留为连续问答优先的可选配置。无法把 9.055 与 10.143 的差值全部归给小导引，四个开关一起变动，存储等环境也可能影响结果。
