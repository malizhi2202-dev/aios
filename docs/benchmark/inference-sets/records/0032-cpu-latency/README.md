# 0032 单路 CPU 输出停顿与预测收益（2026-12-18，部分通过）

基于 dev 354721f 工作区，保留 0031 的冻结程序作对照。上轮 32 题首次策略 10.154 t/s，复用策略 10.239 t/s，输出间隔 P95 分别为 268.15 和 322 ms。此次目标为在保留吞吐的同时缩短输出停顿。测试条件为 8945HX、32 GB、Q8_0、FP32 KV、8 线程、88 槽、纯 CPU、单路 greedy。保持公共模板、MTP、导引模型与滚动预读。拟按条件命中率和延迟限制深度，在调度中计入超时成本，扩展同一专家跨位置计算。先做固定数列诊断，冻结后生成新 32 题，每组从独立空策略目录开始。逐题核对输入、输出、长度和停止原因。联合运行不推断单项收益。

## 从仓库根运行的命令

```powershell
New-Item -ItemType Directory output/cpu-0032
$d='docs/benchmark/inference-sets/records/0032-cpu-latency'
$b='output/cpu-0032'
$p='docs/benchmark/records/cpu-common-20261218'
$man='aios-inference/Cargo.toml'
$env:RUSTFLAGS='-C target-cpu=native'
cargo build --manifest-path $man --offline --features host --release --example qwen4 --example guide *> "$d/build.txt";Get-Content "$d/build.txt" -Tail 12
if($LASTEXITCODE){exit 1};Copy-Item aios-inference/target/release/examples/qwen4.exe "$b/qwen4.exe"
Copy-Item aios-inference/target/release/examples/guide.exe "$b/guide.exe"
Get-FileHash "$b/qwen4.exe","$b/guide.exe","output/cpu-0031/qwen4.exe","output/common-cpu-v1/guide.bin","output/qwen4-q8-v1/hashes.tsv","output/qwen4-mtp-q8-v1/hashes.tsv" |Format-List > "$d/frozen.txt";cargo test --manifest-path $man --offline --release --features host --lib -- host::scheduler host::q8 host::qwen4 host::guide host::generic host::adaptive host::reuse --test-threads=1 *> "$d/native.txt"
Get-Content "$d/native.txt" -Tail 12

$d='docs/benchmark/inference-sets/records/0032-cpu-latency'
$b='output/cpu-0032'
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
$env:AIOS_CPU_POLICY_DIR='off'
$env:AIOS_CPU_DRAFT_MAX='4';$env:AIOS_CPU_ROLLING='1'
$env:AIOS_CPU_LATENCY_MS='240';foreach($variant in 'plain','old','deep'){ if($variant -eq 'plain'){$env:AIOS_Q4_MTP=$null;$env:AIOS_CPU_GUIDE=$null;$env:AIOS_CPU_AUTO='0'}else{$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1';$env:AIOS_CPU_GUIDE='output/common-cpu-v1/guide.bin';$env:AIOS_CPU_AUTO='1'}
$env:AIOS_QWEN4_EXE=if($variant -eq 'old'){'output/cpu-0031/qwen4.exe'}else{"$b/qwen4.exe"}
node tools/qwen4-cpu.cjs '请依次写出从1到100的整数，每个数字之间用英文逗号加一个空格分隔。只输出数列，不要解释。' 128 88 *> "$d/$variant.txt";if($LASTEXITCODE){exit 1};if($variant -ne 'plain'){node tools/qwen4-compare.cjs "$d/plain.txt" "$d/$variant.txt" > "$d/$variant-check.json"
if($LASTEXITCODE){exit 2};node tools/qwen4-policy-check.cjs "$d/$variant.txt" > "$d/$variant-epochs.json";if($LASTEXITCODE){exit 3};Get-Content "$d/$variant-check.json" -First 12
Get-Content "$d/$variant.txt" |Select-String 'attempted=4' |Measure-Object}}

$d='docs/benchmark/inference-sets/records/0032-cpu-latency'
$b='output/cpu-0032'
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
$env:AIOS_QWEN4_EXE=if($name -eq 'control'){'output/cpu-0031/qwen4.exe'}else{"$b/qwen4.exe"}
node tools/qwen4-cpu.cjs "--set=$set" 64 88 *> "$d/$name.txt"
if($LASTEXITCODE){Get-Content "$d/$name.txt" -Tail 6
exit 1}
Get-FileHash "$b/$name/*.policy"|Format-List > "$d/$name-policy.txt"
if($name -ne 'control'){ node tools/qwen4-compare.cjs "$d/control.txt" "$d/$name.txt" > "$d/$name-check.json"
if($LASTEXITCODE){exit 2};Get-Content "$d/$name-check.json" -First 16};node tools/qwen4-summary.cjs $set "$d/$name.txt" > "$d/$name.json";if($LASTEXITCODE){exit 3};node tools/qwen4-policy-check.cjs "$d/$name.txt" > "$d/$name-epochs.json"
if($LASTEXITCODE){exit 4};Get-Content "$d/$name.json" -First 10}
```


## 冻结与测试

[构建记录](build.txt)和[摘要](frozen.txt)对应 0031 版 08ae54a6b069 与 0032 版 4be917e92dcf，使用同一份导引模型、主干与 MTP 权重。[原生 CPU 测试](native.txt)通过 22 项，覆盖五位置本地 Q8 投影对照、预测成功率更新、降级后的重试和超时成本。每次验证将耗时超过 240 ms 的部分按一半加到调度比较成本中，原始耗时保持不变。三步及以上若对应深度近期平均耗时超目标会暂缓追加。命中率只更新到首个错误位置。受限的每种深度每八次放行一次。调度历史包含延迟配置和加权探测成本，命中率与各深度耗时仅在当前进程学习。

## 固定数列诊断

[关闭预测](plain.txt)为 8.810 t/s。[0031](old.txt) 为 14.199，[0032](deep.txt) 为 13.569，下降 4.43%。[旧版](old-check.json)和[新版](deep-check.json)均与关闭预测的 128 个输出 ID 和停止原因完全一致。两组均选 Combined，见[旧策略](old-epochs.json)与[新策略](deep-epochs.json)。[间隔统计](deep-gaps.jsonl)显示新版因超时缩短预测 21 次，四步从 14 次降至 1 次，三步 3 次，两步 18 次。所有草稿均采纳。跨位置路由结果复用从 1393 增至 6623 次，其中第三位置起 3810 次。每个首字后输出的平均专家等待由 4.118 增至 4.320 ms。输出间隔 P95 从 292.726 降至 213.201 ms，超过 240 ms 从 14 次降至 2 次，超过 300 ms 从 4 次降至 1 次。这是高度重复负载，缩短预测会放弃有效草稿，不能推广到普通问答。

```powershell
$d='docs/benchmark/inference-sets/records/0032-cpu-latency'
node "$d/gaps.cjs" plain old deep | Tee-Object "$d/deep-gaps.jsonl"
```

## 正式对照

冻结后首次生成[0032 题集](../../0032-4e8b15a92c23eead.tsv)，v3 种子 4e8b15a92c23eead，32 个请求。抽查有中文编程短问、声学解释、英文摄影问题和展签写作等。按文件顺序单路执行，保留每题原定输出上限。批次、工作区作为题集元数据，宿主控制台不模拟多路并发和会话隔离。解码吞吐按每题首字后输出总量除以对应解码总秒数。P95 按最近秩统计，同次确认的后续 ID 间隔为零，另列按实际整批返回计的 P95。

### 重启回归计划

新题对照后复制各自策略文件，反向启动 0032、0031 各一次，复查跨进程策略恢复和长回答 ID，参考 [0029 日志](../../../records/cpu-common-20261218/release-long.txt)。原始策略目录不再写入。固定题仅作诊断。

```powershell
$d='docs/benchmark/inference-sets/records/0032-cpu-latency'
$b='output/cpu-0032'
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
foreach($name in 'candidate','control'){ $env:AIOS_QWEN4_EXE=if($name -eq 'control'){'output/cpu-0031/qwen4.exe'}else{"$b/qwen4.exe"}
$env:AIOS_CPU_POLICY_DIR="$b/restart-$name"
New-Item -ItemType Directory "$b/restart-$name" -ErrorAction Stop
Copy-Item "$b/$name/*.policy" "$b/restart-$name"
node tools/qwen4-cpu.cjs '请用四段话给中学生介绍计算机的内存、硬盘、处理器和缓存是怎样配合的。每段给一个具体例子。' 256 88 *> "$d/long-$name.txt"
if($LASTEXITCODE){exit 1}
node tools/qwen4-compare.cjs "$p/release-long.txt" "$d/long-$name.txt" > "$d/long-$name-check.json"
if($LASTEXITCODE){exit 2}
node tools/qwen4-policy-check.cjs "$d/long-$name.txt" > "$d/long-$name-epochs.json"
if($LASTEXITCODE){exit 3}
Get-Content "$d/long-$name.txt" -First 1
Get-Content "$d/long-$name-check.json" -First 13}
node "$d/gaps.cjs" long-control long-candidate > "$d/long-gaps.jsonl"
```

[0031 对照原始日志](control.txt)和[汇总](control.json)记录 1125 输入、1248 输出、1216 首字后 ID，输入 26–49 个 ID，输入加上限最大 106。自动模板复用 465 个位置，第一次请求无模板命中，所有请求均到达上限。空策略启动，初始 Native，[两轮探测](control-epochs.json)均保留 Native，84/757 次为探测，生成 9.652 t/s，P95 213.057 ms，首字中位 2.684 秒。新旧版的启动记录均为 direct=true、wide=true、8 线程、88 槽、FP32 KV、MTP 开启、522 导引类别、40960 行 VNNI，独立置信门 adaptive=false，启用公共模板、自动调度、四步上限和滚动预读，history=false。新版额外显示 latency_ms=240。策略摘要见[对照](control-policy.txt)和[候选](candidate-policy.txt)。

### 同题结果

[候选原始日志](candidate.txt)、[汇总](candidate.json)、[策略顺序](candidate-epochs.json)、[逐题差异](candidate-check.json)和[间隔统计](gaps.jsonl)。运行 `node "$d/gaps.cjs" control candidate > "$d/gaps.jsonl"` 复算间隔。32 题的输入、1248 个输出 ID、输出长度与停止原因完全相同。新版 26 题生成更快，25 题首字更快。

| 指标 | 0031 | 0032 |
| --- | ---: | ---: |
| 单路解码 t/s | 9.652 | 10.185 |
| 达到 10 t/s 的题数 | 11 | 19 |
| 单题最慢至最快 t/s | 8.206–11.966 | 8.897–12.260 |
| 解码秒数 | 125.983 | 119.393 |
| 全程秒数 | 218.651 | 208.804 |
| 首字中位 / P95 秒 | 2.684 / 4.702 | 2.546 / 4.419 |
| 输出间隔 P50 / P95 / P99 ms | 123.252 / 213.057 / 267.422 | 113.743 / 219.649 / 263.120 |
| 实际批次返回 P95 / 最大 ms | 229.673 / 393.863 | 230.986 / 382.045 |
| 超过 240 / 300 ms 的次数 | 26 / 7 | 30 / 8 |
| 主干调用 / 实际评估位置 | 775 / 1322 | 737 / 1348 |
| 预测采纳 / 提议 | 441 / 547 | 479 / 611 |
| 跨位置路由结果复用 / 其中第三位置起 | 2349 / 0 | 34721 / 18708 |
| 滚动预读 / 每输出平均等待 ms | 395 / 12.531 | 2191 / 13.182 |
| 每输出 MoE ms / 估算专家读取 MiB | 45.318 / 114.252 | 44.647 / 114.071 |
| 峰值工作集 GiB / 进程 CPU 秒 | 14.572 / 1248.250 | 14.572 / 1200.109 |

| 风格，各 8 题 | 旧 / 新 t/s | 旧 / 新间隔 P95 ms |
| --- | ---: | ---: |
| short | 9.543 / 10.325 | 211.7 / 213.8 |
| long | 9.758 / 10.204 | 210.5 / 204.3 |
| brief | 9.202 / 10.092 | 248.8 / 224.5 |
| medium | 10.072 / 10.122 | 202.5 / 223.8 |

新版两轮分别选 Joint 和 Chain，探测 84/719 次，导引参与验证 13 次，均命中。因条件命中率缩短 4 次，因耗时缩短 78 次。两步验证 88 次，56 全中、19 部分、13 全拒。三步 8 次，2 全中、5 部分、1 全拒。四步 1 次全中。两版选出的模式不同，复用总数包含策略触发频率变化。没有实测 SSD 物理流量或内存带宽。仅一次正序同题，系统负载、缓存和策略探测存在波动，5.52% 为本次联合差值。未证明单项因果、稳定提速或长尾改善。单路未到 10.5 或 15 t/s，未做外部质量、并发、来宾和 GPU 验收。

### 重启结果

[0032 原始记录](long-candidate.txt)与[0031 原始记录](long-control.txt)均显示 history=true。相对 0029 固定参考，[新版](long-candidate-check.json)和[旧版](long-control-check.json)的 256 个输出 ID、停止和输入均一致。[新版策略](long-candidate-epochs.json)从 cursor 293 沿用 Chain，结束时没有完成新一轮选型。[旧版策略](long-control-epochs.json)从 cursor 331 沿用 Native，随后改用 Packed。新版主干调用从 177 降至 169，生成却从 9.627 降至 8.918 t/s（−7.36%）。[长题间隔](long-gaps.jsonl)显示 P95 从 189.618 升至 237.961 ms，超过 240 ms 从 4 增到 12 次。新版按命中率和时间分别截短 15、23 次，第三位置起复用 5421 次。两版起点和策略不同，无法据此单独归因于某个计算内核。

### 结论与验证

部分通过。主库手动入口保持原样。三项改动保留在可选的 `AIOS_CPU_AUTO=1` 路径。Qwen4 的 `AIOS_CPU_LATENCY_MS` 默认为 240，设 0 可禁用时间惩罚及基于时间的截短，条件命中率控制仍生效。下次优先在请求变化且近期每 ID 代价、停顿同时变差时，提前复核保留的策略。应对比相同策略起点，增加反序和多轮数据。

[无默认特性](no-default.txt) 34 项、[常规 host CPU](portable.txt) 22 项、[全目标检查](check-final.txt)、[Node](node.txt) 9 项通过。主机为 Windows，未修改来宾。

```powershell
$d='docs/benchmark/inference-sets/records/0032-cpu-latency'
$b='output/cpu-0032'
$p='docs/benchmark/records/cpu-common-20261218'
$man='aios-inference/Cargo.toml'
cargo test --manifest-path $man --offline --no-default-features *> "$d/no-default.txt"
Get-Content "$d/no-default.txt"|Select-String 'test result:|error'
cargo check --manifest-path $man --all-targets --offline --features host *> "$d/check-final.txt";Get-Content "$d/check-final.txt" -Tail 7;cargo test --manifest-path $man --offline --features host --lib -- host::scheduler host::q8 host::qwen4 host::guide host::generic host::adaptive host::reuse --test-threads=1 *> "$d/portable.txt";Get-Content "$d/portable.txt" -Tail 4
node --test tools/experiments.test.cjs tools/qwen4-summary.test.cjs *> "$d/node.txt";Get-Content "$d/node.txt" -Tail 10;git -c core.safecrlf=false diff --check
node tools/experiments.cjs --check
```
