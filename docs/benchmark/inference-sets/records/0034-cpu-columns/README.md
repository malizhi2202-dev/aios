# 0034 路由专家列布局整模型对照

2026-12-18，Windows，dev 354721f 工作区。上一轮[单专家离线测量](../0033-cpu-sparse/README.md)按列保留全部 Down 权重，单线程吞吐提升 4.31–6.07%，浮点归约有微小差异。本次用同一个可执行程序切换布局，验证放到 8 线程、磁盘读取和多位置验证后能否提速，检查每个 token。对照程序使用原始 Q8_0，候选通过 AIOS_CPU_DOWN_COLUMNS 使用 40 层路由专家 Down 预排文件。MTP 保持原格式。预排离线进行，保留原模型。全部单路、纯 CPU，8945HX，32 GB，88 槽，FP32 KV，MTP 和导引，自动调度，模板复用，240 ms 延迟软目标。冻结后新题 32 道空策略目录正序，复制策略后反向复测一条 256 token 固定长题，保留不一致证据。

## 仓库根目录命令

```powershell
New-Item -ItemType Directory output/cpu-0034
$d='docs/benchmark/inference-sets/records/0034-cpu-columns'
$b='output/cpu-0034'
$p='docs/benchmark/records/cpu-common-20261218'
$man='aios-inference/Cargo.toml'
$env:RUSTFLAGS='-C target-cpu=native'
cargo build --manifest-path $man --offline --features host --release --example qwen4 --example guide *> "$d/build.txt";Get-Content "$d/build.txt" -Tail 12
if($LASTEXITCODE){exit 1};Copy-Item aios-inference/target/release/examples/qwen4.exe "$b/qwen4.exe"
Copy-Item aios-inference/target/release/examples/guide.exe "$b/guide.exe"
Get-FileHash "$b/qwen4.exe","$b/guide.exe","output/cpu-0033/qwen4.exe","output/common-cpu-v1/guide.bin","output/qwen4-q8-v1/hashes.tsv","output/qwen4-mtp-q8-v1/hashes.tsv" |Format-List > "$d/frozen.txt";cargo test --manifest-path $man --offline --release --features host --lib -- host::scheduler host::q8 host::qwen4 host::guide host::generic host::adaptive host::reuse --test-threads=1 *> "$d/native.txt"
Get-Content "$d/native.txt" -Tail 12

$d='docs/benchmark/inference-sets/records/0034-cpu-columns'
$b='output/cpu-0034'
$p='docs/benchmark/records/cpu-common-20261218'
& "$b/qwen4.exe" pack-columns models/qwen4-parts output/qwen4-q8-v1 "$b/columns" *> "$d/pack.txt"
Get-Content "$d/pack.txt" -Tail 4
if($LASTEXITCODE){exit 1}
& "$b/qwen4.exe" verify-columns models/qwen4-parts output/qwen4-q8-v1 "$b/columns" *> "$d/verify.txt"
Get-Content "$d/verify.txt" -Tail 4
if($LASTEXITCODE){exit 2}
Copy-Item "$b/columns/manifest.tsv" "$d/manifest.tsv"

$d='docs/benchmark/inference-sets/records/0034-cpu-columns'
$b='output/cpu-0034'
$p='docs/benchmark/records/cpu-common-20261218'
$env:AIOS_QWEN4_EXE="$b/qwen4.exe"
$env:AIOS_CPU_AUTO='1'
$env:AIOS_CPU_HEADER='1'
$env:AIOS_Q4_THREADS='8'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_CPU_GUIDE='output/common-cpu-v1/guide.bin'
$env:AIOS_CPU_KV='fp32'
$env:AIOS_CPU_REBALANCE=$null
$env:AIOS_Q4_BUFFERED=$null
$env:AIOS_CPU_TILE_MODE=$null
$env:AIOS_CPU_NO_PIN=$null
$env:AIOS_CPU_DRAFT_MAX='4'
$env:AIOS_CPU_ROLLING='1'
$env:AIOS_CPU_LATENCY_MS="240"
if((Test-Path "$b/control") -or (Test-Path "$b/candidate")){throw "expected new history directory"}
$set=node tools/New-InferenceSet.cjs
if($LASTEXITCODE){exit 1}
$set|Tee-Object -FilePath "$d/set.txt"
Get-Content -Encoding utf8 $set -First 4;foreach($name in 'control','candidate'){ $env:AIOS_CPU_POLICY_DIR="$b/$name"
$env:AIOS_CPU_DOWN_COLUMNS=if($name -eq 'candidate'){"$b/columns"}else{$null}
node tools/qwen4-cpu.cjs "--set=$set" 64 88 *> "$d/$name.txt"
if($LASTEXITCODE){Get-Content "$d/$name.txt" -Tail 6
exit 1}
Get-FileHash "$b/$name/*.policy"|Format-List > "$d/$name-policy.txt"
if($name -ne 'control'){ node tools/qwen4-compare.cjs "$d/control.txt" "$d/$name.txt" > "$d/$name-check.json"
if($LASTEXITCODE){Write-Output 'ID mismatch, see check.json'};Get-Content "$d/$name-check.json" -First 16};node tools/qwen4-summary.cjs $set "$d/$name.txt" > "$d/$name.json";if($LASTEXITCODE){exit 3};node tools/qwen4-policy-check.cjs "$d/$name.txt" > "$d/$name-epochs.json"
if($LASTEXITCODE){exit 4};Get-Content "$d/$name.json" -First 10}

$d='docs/benchmark/inference-sets/records/0034-cpu-columns'
$b='output/cpu-0034'
$p='docs/benchmark/records/cpu-common-20261218'
$env:AIOS_QWEN4_EXE="$b/qwen4.exe"
$env:AIOS_CPU_AUTO='1'
$env:AIOS_CPU_HEADER='1'
$env:AIOS_Q4_THREADS='8'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_CPU_GUIDE='output/common-cpu-v1/guide.bin'
$env:AIOS_CPU_KV='fp32'
$env:AIOS_CPU_REBALANCE=$null
$env:AIOS_Q4_BUFFERED=$null
$env:AIOS_CPU_TILE_MODE=$null
$env:AIOS_CPU_NO_PIN=$null
$env:AIOS_CPU_ROLLING='1'
$env:AIOS_CPU_LATENCY_MS='240'
$env:AIOS_CPU_DRAFT_MAX='4'
foreach($name in 'candidate','control'){ $env:AIOS_CPU_DOWN_COLUMNS=if($name -eq 'candidate'){"$b/columns"}else{$null}
$env:AIOS_CPU_POLICY_DIR="$b/restart-$name"
New-Item -ItemType Directory "$b/restart-$name" -ErrorAction Stop
Copy-Item "$b/$name/*.policy" "$b/restart-$name"
node tools/qwen4-cpu.cjs '请用四段话给中学生介绍计算机的内存、硬盘、处理器和缓存是怎样配合的。每段给一个具体例子。' 256 88 *> "$d/long-$name.txt"
if($LASTEXITCODE){exit 1}
node tools/qwen4-compare.cjs "$p/release-long.txt" "$d/long-$name.txt" > "$d/long-$name-check.json"
if($LASTEXITCODE){Write-Output 'ID mismatch, see check.json'}
node tools/qwen4-policy-check.cjs "$d/long-$name.txt" > "$d/long-$name-epochs.json"
if($LASTEXITCODE){exit 3}
Get-Content "$d/long-$name.txt" -First 1
Get-Content "$d/long-$name-check.json" -First 13}
node "$d/gaps.cjs" long-control long-candidate > "$d/long-gaps.jsonl"
```

## 冻结与转换

[原生构建](build.txt)、[二进制与模型摘要](frozen.txt)、[原生 CPU 测试](native.txt)。两组均用 cdddc7754a42，保留 0033 程序摘要作为来源参考。26 项原生测试通过，另有两个单独运行过的 0033 稀疏诊断默认忽略。按列计算在 1 个位置、5 个位置和 3 个线程的不等长切分下与同次序的标量参考一致。Q8 字节以列为单位排列，原 FP16 尺度展开为 FP32，无重新量化或通道过滤。该布局和原布局浮点归约次序不同。

[生成](pack.txt)在主干 40 层逐层验证原始 Down 的 SHA-256，写入新目录 `output/cpu-0034/columns`，耗时 24.429 秒。[完整读回](verify.txt)耗时 5.932 秒，40 层均与[清单](manifest.tsv)一致。原始缓存完整保留，新增 40 × 301,989,888 字节（11.25 GiB）以及清单。启用时每个路由专家总大小 3,407,872 字节，比原来多 65,536 字节。以 40 × 88 槽计，额外常驻容量上限 220 MiB，不含临时缓冲。首次生成和独立哈希核验不计入推理。每次加载检查源清单、格式和长度。策略键区分布局。

## 新题同机对照

[0034 首次题集](../../0034-4b41fb7411b9f6df.tsv)使用 v3、种子 4b41fb7411b9f6df。抽查包括无障碍闹钟、英文环保问题、摄影和面试。按文件顺序和每题原上限串行执行，批次与工作区仅作元数据。去掉每题首字后的输出量除以相应总生成时间。P95 使用最近秩，同批后续 ID 的输出间隔为零。估算读取量按每个缺失专家和额外预读对应的有效载荷计算，不含 MTP 或系统层实际 SSD 计数。

[原布局日志](control.txt)、[汇总](control.json)、[策略阶段](control-epochs.json)和[策略摘要](control-policy.txt)。共 1146 输入 ID，单题 27–51，输入加上限最大 111，模板复用 465 个位置。1230 输出 ID，3 题以 EOS 停止，其余到上限。两轮依次选择 Chain、Combined。保持窗口内延长和缩短均为 15 次。去首字后 1198 ID，9.886 t/s，P95 间隔 245.551 ms。两组均开 direct、wide、MTP、公共模板、自动调度、fast、滚动预读和四步上限，FP32 KV、522 导引类别、40960 行 VNNI，独立置信门 adaptive=false，初始 history=false。每个专家载荷从 3,342,336 变为 3,407,872 字节。

### 辅助核查

[匹配脚本](matched.cjs)在每题相同输出前缀内选取同位置的真实调用，仅当策略、预测数、采纳数、共享复用数、缺失、预读、预读命中和额外滚动预读数量均相同才纳入。排除同批额外 ID。这些是调用级描述，未强制相同专家访问序列，受缓存和选择偏差影响。完整吞吐口径始终使用全部题目。

```powershell
$d='docs/benchmark/inference-sets/records/0034-cpu-columns'
$b='output/cpu-0034'
$p='docs/benchmark/records/cpu-common-20261218'
node "$d/gaps.cjs" control candidate > "$d/gaps.jsonl"
node "$d/matched.cjs" control candidate > "$d/matched.json";node "$d/matched.cjs" long-control long-candidate > "$d/long-matched.json"
node tools/qwen4-compare.cjs "$d/long-control.txt" "$d/long-candidate.txt" > "$d/long-check.json"
Get-Content "$d/long-check.json" -First 16;Get-Content "$d/matched.json" -First 20
```

### 首次结果与反向复测计划

[列布局日志](candidate.txt)、[汇总](candidate.json)、[调度](candidate-epochs.json)、[策略摘要](candidate-policy.txt)与[同题差异](candidate-check.json)。首次 9.886 → 10.928 t/s，+10.54%，1230 ID、输入与停止条件完全相同，28 题生成更快、31 题首字更快。原布局的初次加载耗时偏长，自动选型也不完全相同。追加同一套题、相同顺序和上限、两个新的空策略目录，先列布局再原布局，排查启动先后影响。固定长题回归在两轮之间执行，不计入综合成绩。

```powershell
$d='docs/benchmark/inference-sets/records/0034-cpu-columns'
$b='output/cpu-0034'
$p='docs/benchmark/records/cpu-common-20261218'
$env:AIOS_QWEN4_EXE="$b/qwen4.exe"
$env:AIOS_CPU_AUTO='1'
$env:AIOS_CPU_HEADER='1'
$env:AIOS_Q4_THREADS='8'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_CPU_GUIDE='output/common-cpu-v1/guide.bin'
$env:AIOS_CPU_KV='fp32'
$env:AIOS_CPU_REBALANCE=$null
$env:AIOS_Q4_BUFFERED=$null
$env:AIOS_CPU_TILE_MODE=$null
$env:AIOS_CPU_NO_PIN=$null
$env:AIOS_CPU_DRAFT_MAX='4'
$env:AIOS_CPU_ROLLING='1'
$env:AIOS_CPU_LATENCY_MS="240"
$set=Get-Content "$d/set.txt"
foreach($name in 'candidate','control'){ $env:AIOS_CPU_POLICY_DIR="$b/reverse-$name"
if(Test-Path $env:AIOS_CPU_POLICY_DIR){throw "new directory required"}
$env:AIOS_CPU_DOWN_COLUMNS=if($name -eq 'candidate'){"$b/columns"}else{$null}
node tools/qwen4-cpu.cjs "--set=$set" 64 88 *> "$d/reverse-$name.txt"
if($LASTEXITCODE){Get-Content "$d/reverse-$name.txt" -Tail 6
exit 1}
Get-FileHash "$b/reverse-$name/*.policy"|Format-List > "$d/reverse-$name-policy.txt"
node tools/qwen4-compare.cjs "$d/control.txt" "$d/reverse-$name.txt" > "$d/reverse-$name-check.json"
if($LASTEXITCODE){Write-Output "mismatch"}
node tools/qwen4-summary.cjs $set "$d/reverse-$name.txt" > "$d/reverse-$name.json"
if($LASTEXITCODE){exit 3}
node tools/qwen4-policy-check.cjs "$d/reverse-$name.txt" > "$d/reverse-$name-epochs.json"
if($LASTEXITCODE){exit 4}
Get-Content "$d/reverse-$name.json" -First 10}
node "$d/gaps.cjs" reverse-control reverse-candidate > "$d/reverse-gaps.jsonl"
node "$d/matched.cjs" reverse-control reverse-candidate > "$d/reverse-matched.json"
node tools/qwen4-compare.cjs "$d/reverse-control.txt" "$d/reverse-candidate.txt" > "$d/reverse-check.json";Get-Content "$d/reverse-check.json" -First 16
```

### 自动策略重启长题

[原布局](long-control.txt)从游标 257 恢复 Combined，[按列](long-candidate.txt)从游标 231 恢复 Chain。[原策略](long-control-epochs.json)与[列策略](long-candidate-epochs.json)均为 history=true。[原布局对照](long-control-check.json)、[列布局对照](long-candidate-check.json)均与 0029 参考一致，[两者互比](long-check.json)的输入 50 个 ID、输出 256 个 ID，停止均为 limit。原布局 9.7467 → 按列 8.9743 t/s，下降 7.93%。首字 7.722 → 7.920 秒。[间隔](long-gaps.jsonl) P95 221.142 → 232.256 ms，等待 8.240 → 4.908 ms/输出。因恢复策略不同，没有满足[相同调用筛选条件](long-matched.json)的样本，不能将退步单独归因给列布局。

### 追加固定设置诊断

两轮综合题结束后，原布局先行，关闭自动调度与策略恢复，保留 MTP、导引、模板和上下文等相同条件。复测同一长题，比较输出一致性、等负载调用和耗时。该诊断不计入 32 题综合结果。

```powershell
$d='docs/benchmark/inference-sets/records/0034-cpu-columns'
$b='output/cpu-0034'
$p='docs/benchmark/records/cpu-common-20261218'
$env:AIOS_QWEN4_EXE="$b/qwen4.exe"
$env:AIOS_CPU_AUTO='0'
$env:AIOS_CPU_HEADER='1'
$env:AIOS_Q4_THREADS='8'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_CPU_GUIDE='output/common-cpu-v1/guide.bin'
$env:AIOS_CPU_KV='fp32'
$env:AIOS_CPU_REBALANCE=$null
$env:AIOS_Q4_BUFFERED=$null
$env:AIOS_CPU_TILE_MODE=$null
$env:AIOS_CPU_NO_PIN=$null
$env:AIOS_CPU_ROLLING='1'
$env:AIOS_CPU_LATENCY_MS='240'
$env:AIOS_CPU_DRAFT_MAX='4'
foreach($name in 'control','candidate'){ $env:AIOS_CPU_DOWN_COLUMNS=if($name -eq 'candidate'){"$b/columns"}else{$null}
$env:AIOS_CPU_POLICY_DIR='off'
node tools/qwen4-cpu.cjs '请用四段话给中学生介绍计算机的内存、硬盘、处理器和缓存是怎样配合的。每段给一个具体例子。' 256 88 *> "$d/fixed-$name.txt"
if($LASTEXITCODE){exit 1}
node tools/qwen4-compare.cjs "$p/release-long.txt" "$d/fixed-$name.txt" > "$d/fixed-$name-check.json"
if($LASTEXITCODE){Write-Output 'ID mismatch, see check.json'}
Get-Content "$d/fixed-$name.txt" -First 1
Get-Content "$d/fixed-$name-check.json" -First 13}
node "$d/gaps.cjs" fixed-control fixed-candidate > "$d/fixed-gaps.jsonl"
node tools/qwen4-compare.cjs "$d/fixed-control.txt" "$d/fixed-candidate.txt" > "$d/fixed-check.json"
node "$d/matched.cjs" fixed-control fixed-candidate > "$d/fixed-matched.json"
Get-Content "$d/fixed-check.json" -First 15
```

## 两轮综合

反序的原布局和列布局均从空策略目录启动，两轮选型都保留 Chain。记录见[原布局](reverse-control.txt)、[原汇总](reverse-control.json)、[原策略](reverse-control-epochs.json)、[列布局](reverse-candidate.txt)、[列汇总](reverse-candidate.json)、[列策略](reverse-candidate-epochs.json)。[反序互比](reverse-check.json)及与首次原布局的[对照](reverse-control-check.json)和[列布局对照](reverse-candidate-check.json)都没有 ID、输入、长度或停止原因差异。每组每轮 1146 输入、1230 输出、1198 个首字后 ID。合并统计覆盖相同 32 题各跑两遍。复算用 `node "$d/aggregate.cjs" > "$d/aggregate.json"`，见[汇总](aggregate.json)、[脚本](aggregate.cjs)、[正序间隔](gaps.jsonl)和[反序间隔](reverse-gaps.jsonl)。

| 指标 | 原布局 | 列布局 |
| --- | ---: | ---: |
| 正序生成 t/s | 9.886 | 10.928 |
| 反序生成 t/s | 10.811 | 10.879 |
| 两轮合并 t/s | 10.328 | 10.903 |
| 解码总秒数 | 231.990 | 219.749 |
| 达到 10.5 t/s 的请求 / 64 | 28 | 37 |
| 首字中位 / P95 秒 | 2.678 / 4.754 | 2.413 / 4.271 |
| 输出间隔 P95 / P99 ms | 232.859 / 282.748 | 217.391 / 266.692 |
| 超过 240 / 300 ms 次数 | 92 / 10 | 50 / 10 |
| 每输出 MoE / 读取等待 ms | 43.312 / 12.251 | 39.402 / 6.500 |
| 估算每输出读取载荷 MiB | 115.696 | 117.134 |
| 正序 / 反序工作集峰值 GiB | 14.540 / 14.578 | 14.768 / 14.831 |
| 正序 / 反序进程 CPU 秒 | 1215.171 / 1160.390 | 1201.406 / 1207.906 |
| 正序 / 反序全程秒数 | 216.481 / 199.409 | 191.620 / 192.148 |
| short 单路 t/s | 10.342 | 10.953 |
| long 单路 t/s | 10.041 | 10.528 |
| brief 单路 t/s | 9.793 | 10.443 |
| medium 单路 t/s | 11.106 | 11.663 |

两轮列布局合计快 5.57%，两轮单独为 +10.54% 和 +0.63%，更快的题目分别为 28 和 18 题。按列两次均超过 10.5，未到 15 t/s。反序列布局超过 300 ms 有 7 次，原布局为 3 次。[正序匹配](matched.json)的 268 次调用，平均耗时 167.217 → 157.373 ms，[反序匹配](reverse-matched.json)的 371 次调用为 157.902 → 158.178 ms。两轮匹配中的平均等待均下降。不能将总差异全部归于内核算力，不同文件、读延迟、系统负载与策略都会影响成绩。

## 长题固定预测结果及结论

[原布局日志](fixed-control.txt)和[按列日志](fixed-candidate.txt)都显示 auto=false、fast=false、history=false、initial=Fixed、vnni_rows=0。两组各 104 次单步提议，采纳 77 次，未使用多步。[原布局参考](fixed-control-check.json)、[列布局参考](fixed-candidate-check.json)、[两版互比](fixed-check.json)的 256 个输出完全一致。[间隔](fixed-gaps.jsonl) P95 从 193.448 升至 196.031 ms，首字从 7.797 降至 7.339 秒。吞吐 9.5538 → 9.4377 t/s，下降 1.21%。[匹配](fixed-matched.json)覆盖 178/178 次，平均每次调用耗时 149.922 → 151.767 ms，MoE 57.312 → 56.241 ms，等待 12.134 → 7.660 ms。减少读取等待未必等比例减少全部计算耗时。固定设置同时改变两组的策略和启动顺序，与自动重启两组的差异不能只归因于某一开关。

保留显式可选入口 `AIOS_CPU_DOWN_COLUMNS=output/cpu-0034/columns`，默认仍为原布局。未替换源文件，没有启用剪枝。当前证据仅涉及 Windows 宿主机这套 Q8 CPU 路径。不能外推至相同 ID 在任何输入下都一致，未测其他机器、直接 SSD 流量、独立问答质量、并发、GPU 或来宾。后续优先对照相同策略的多条长回答和多位置复用，分离专家计算与存储影响。

[无默认特性](no-default.txt) 34 项、[全目标检查](check-final.txt)、[常规 CPU](portable.txt)和[原生 CPU](native.txt)各 26 项、[Node](node.txt) 11 项通过。两项 0033 稀疏诊断在本次常规测试中忽略，未重跑。

```powershell
$d='docs/benchmark/inference-sets/records/0034-cpu-columns'
$b='output/cpu-0034'
$p='docs/benchmark/records/cpu-common-20261218'
$man='aios-inference/Cargo.toml'
cargo test --manifest-path $man --offline --no-default-features *> "$d/no-default.txt"
Get-Content "$d/no-default.txt"|Select-String 'test result:|error'
cargo check --manifest-path $man --all-targets --offline --features host *> "$d/check-final.txt";Get-Content "$d/check-final.txt" -Tail 7;cargo test --manifest-path $man --offline --features host --lib -- host::scheduler host::q8 host::qwen4 host::guide host::generic host::adaptive host::reuse --test-threads=1 *> "$d/portable.txt";Get-Content "$d/portable.txt" -Tail 4
node --test tools/experiments.test.cjs tools/qwen4-summary.test.cjs *> "$d/node.txt";Get-Content "$d/node.txt" -Tail 10;git -c core.safecrlf=false diff --check
node tools/experiments.cjs --check
```
