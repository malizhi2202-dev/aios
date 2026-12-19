# 0035 混合布局、通道导引和专家混合精度

2026-12-18，dev 354721f 工作区，Windows 8945HX 32 GB，35B 纯 CPU。前次 [0034](../0034-cpu-columns/README.md) 固定列布局综合 10.903 t/s，自动重启长题退步 7.93%。本次用同一个程序比较全列和按层、专家、预测宽度在线选择。主干 Q8_0、FP32 KV、单路、8 线程、88 槽，原 MTP、导引、公共模板、自动调度、滚动预读和 240 ms 软目标保持不变。复用上轮核验过的列缓存。冻结后生成新 32 题，两组各从空历史目录按原题序运行，反向重启复测 256 ID 长回答。逐题校验输入、输出 ID、长度与停止。

[0033 稀疏度](../0033-cpu-sparse/README.md)显示用静态范数裁剪 448 通道相对 L2 误差约 40%。新方案使用独立校准题的真实激活建立低维投影，结合各专家权重生成小导引模型，在完整专家计算之前预测通道。另做重要通道 Q8、次要 Q4 与两项组合，在本轮新题真实输入上比较专家核时间、有效载荷和误差，未通过正确性评估前不启用近似推理。

## 仓库根目录命令

```powershell
New-Item -ItemType Directory output/cpu-0035
$d='docs/benchmark/inference-sets/records/0035-cpu-hybrid'
$b='output/cpu-0035'
$p='docs/benchmark/records/cpu-common-20261218'
$man='aios-inference/Cargo.toml'
$env:RUSTFLAGS='-C target-cpu=native'
cargo build --manifest-path $man --offline --features host --release --example qwen4 --example guide *> "$d/build.txt";Get-Content "$d/build.txt" -Tail 12
if($LASTEXITCODE){exit 1};Copy-Item aios-inference/target/release/examples/qwen4.exe "$b/qwen4.exe"
Copy-Item aios-inference/target/release/examples/guide.exe "$b/guide.exe"
Get-FileHash "$b/qwen4.exe","$b/guide.exe","output/cpu-0034/qwen4.exe","output/common-cpu-v1/guide.bin","output/qwen4-q8-v1/hashes.tsv","output/qwen4-mtp-q8-v1/hashes.tsv" |Format-List > "$d/frozen.txt";cargo test --manifest-path $man --offline --release --features host --lib -- host::scheduler host::q8 host::qwen4 host::guide host::generic host::adaptive host::reuse --test-threads=1 *> "$d/native.txt"
Get-Content "$d/native.txt" -Tail 12

$d='docs/benchmark/inference-sets/records/0035-cpu-hybrid'
$b='output/cpu-0035'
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
$env:AIOS_CPU_DOWN_COLUMNS='output/cpu-0034/columns'
$env:AIOS_CPU_LAYOUT_AUTO=if($name -eq 'candidate'){'1'}else{'0'}
node tools/qwen4-cpu.cjs "--set=$set" 64 88 *> "$d/$name.txt"
if($LASTEXITCODE){Get-Content "$d/$name.txt" -Tail 6
exit 1}
Get-FileHash "$b/$name/*.policy"|Format-List > "$d/$name-policy.txt"
if($name -ne 'control'){ node tools/qwen4-compare.cjs "$d/control.txt" "$d/$name.txt" > "$d/$name-check.json"
if($LASTEXITCODE){Write-Output 'ID mismatch, see check.json'};Get-Content "$d/$name-check.json" -First 16};node tools/qwen4-summary.cjs $set "$d/$name.txt" > "$d/$name.json";if($LASTEXITCODE){exit 3};node tools/qwen4-policy-check.cjs "$d/$name.txt" > "$d/$name-epochs.json"
if($LASTEXITCODE){exit 4};Get-Content "$d/$name.json" -First 10}

$d='docs/benchmark/inference-sets/records/0035-cpu-hybrid'
$b='output/cpu-0035'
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
foreach($name in 'candidate','control'){ $env:AIOS_CPU_DOWN_COLUMNS='output/cpu-0034/columns'
$env:AIOS_CPU_LAYOUT_AUTO=if($name -eq 'candidate'){'1'}else{'0'}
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

$d='docs/benchmark/inference-sets/records/0035-cpu-hybrid'
$b='output/cpu-0035'
$p='docs/benchmark/records/cpu-common-20261218'
$env:RUSTFLAGS='-C target-cpu=native'
$env:AIOS_CHANNEL_CAL=(Resolve-Path 'docs/benchmark/inference-sets/records/0033-cpu-switch/control.txt').Path
$env:AIOS_SPARSE_LOG=(Resolve-Path "$d/control.txt").Path
cargo test --manifest-path aios-inference/Cargo.toml --offline --features host --release --lib host::qwen4::channel::evaluate -- --ignored --exact --nocapture --test-threads=1 *> "$d/channels.txt"
Get-Content "$d/channels.txt" -Tail 14
if($LASTEXITCODE){exit 1}
```

## 已冻结的布局测试

[构建](build.txt)和[摘要](frozen.txt)对应 4ed59c221857，候选与基线为同一文件，已通过[原生测试](native.txt) 27 项。此后追加的独立通道实验不进入本轮解码。首次生成 [0035 题集](../../0035-74963e02b0c3820f.tsv)，v3 种子 74963e02b0c3820f，抽查包含极差、刺绣展签和英文声学问题。每题使用题集各自的输出上限，工作区和批次仅为元数据，宿主只测单路。两组首题不复用模板，后续总计复用模板位置 465。均 direct=true、wide=true、MTP、522 类导引、40960 行 VNNI、adaptive=false、prefix=true、auto=true、depth=4、rolling=true、latency_ms=240、fast=true、columns=true。原组 hybrid=false，候选 hybrid=true。

每层对 1–5 个验证位置分别统计专家读取与计算时间，先交替取样 16 次，之后每 32 次尝试另一种布局。实际评分为计算耗时加 Down 读耗时的四分之一，按专家记录向该层同宽度均值平滑。单位置给列格式 2% 容差，多位置近似持平时倾向行格式。选择仅在读取时发生，命中直接使用驻留格式。两种布局均只读取一份 Down，不替换 MTP。读取评分权重为实验参数。此次布局统计只在进程中生效，历史文件恢复的是上层预测策略。汇总工具检查读次数、计算次数、复用数及对应的实际载荷。

[固定列布局原始日志](control.txt)、[汇总](control.json)、[策略阶段](control-epochs.json)。输入共 1136 ID，单题 27–49，输入加上限最大 113。1204 输出，3 题 EOS，首字后 1172 ID，解码 119.982 秒，9.768 t/s。分别选 Shared 和 Packed。使用当前新题基线，不能跨题集直接与 0034 的 10.903 作比较。

## 通道实验设计

[实现](../../../../../aios-inference/src/host/qwen4/channel.rs)。取 [0033](../0033-cpu-switch/control.txt) 前 4 题，每题前 8 个输出位置，合计每层 32 个向量为校准集。用二次正交化生成 32 维投影 B。将每个专家的 Gate 与 Up 权重 W 投影为 W·Bᵀ 并以 Q8 压缩，先计算低维特征 Bx，再估计激活绝对值，按预测值选择 448 个通道，提前跳过低分通道的 Gate 和 Up 行。Down 保留完整求和，未改变形状。静态重要性使用校准激活平方和乘对应 Down 列平方范数。Q8/Q4 混合用相同的静态排序把三个矩阵的通道同步分组，再从原始 BF16 分别打包为 Q8_0、Q4_0。量化分块有变化，融合前各自计算 Down 再相加。

正式题集前 4 题作为独立诊断样本，检查与校准集无重复输入。每题取第 1 和第 8 个已生成 ID 作为下一步输入，40 层各从真实命中的八个专家按编号排序循环取一位，共 320 组。检查每题前 9 个输出与归档一致，Q8 参考核逐元素核验。统计原始高激活前 64 个落在所选 448 通道中的数量。每组专家在单线程、内存驻留条件下测量，六种实现采用六轮平衡顺序，中位数为每轮总时间除以 320 后取中位。计入每个专家的在线投影、筛选、计算与分配，权重准备和磁盘读取另计。误差为拼接专家输出向量后的相对 L2，以及最差单样本相对 L2。未在整模型生成中替换近似内核，不把误差解释为问答准确率。

## 整模型结果

[混合布局日志](candidate.txt)、[汇总](candidate.json)、[策略](candidate-epochs.json)、[逐题差异](candidate-check.json)、[间隔](gaps.jsonl)、[分宽度计数](layout.json)。32 题的输入、1204 个输出 ID、长度与停止完全相同。22 题生成更快，23 题首字更快。混合布局两轮选 Packed、Shared。每题首字后 ID 总数除以对应解码总秒数计算吞吐。同一次验证的后续 ID 间隔按零计，P95 使用最近秩。

| 指标 | 全列 | 自动混合 |
| --- | ---: | ---: |
| 单路生成 t/s | 9.768 | 10.072 |
| 达到 10 t/s 的题数 | 13 | 20 |
| 解码秒数 / 全程秒数 | 119.982 / 209.323 | 116.358 / 203.435 |
| 首字中位 / P95 秒 | 2.557 / 4.750 | 2.509 / 4.513 |
| 输出间隔 P95 / P99 ms | 220.364 / 277.527 | 225.726 / 298.299 |
| 超过 240 / 300 ms | 32 / 8 | 33 / 10 |
| 实际调用 / 草稿采纳 | 748 / 424 | 743 / 429 |
| 每输出 MoE / 读取等待 ms | 42.703 / 8.947 | 42.102 / 9.039 |
| 每输出估算专家读取 MiB | 115.195 | 113.749 |
| 峰值工作集 GiB / CPU 秒 | 14.753 / 1228.218 | 14.799 / 1216.437 |
| short / long t/s | 9.597 / 9.800 | 9.855 / 10.144 |
| brief / medium t/s | 9.358 / 10.241 | 9.538 / 10.665 |

每类 8 题。混合布局首字后行读取 26594 次、列读取 14937 次。按 1/2/3/4 个位置分组，列读取比例依次 68.78%、25.35%、27.10%、42.60%，最后一组仅 9 次调用。列计算 202854 次，行计算 168002 次，另外 57624 个位置复用此前计算。读取和计算比例不同，因缓存命中时直接使用驻留格式。首轮吞吐 +3.11%，间隔 P95 略升，单次正序且预测策略不同，不能分离选型、布局和系统波动影响。

[长题全列](long-control.txt)恢复游标 303 的 Packed，[长题混合](long-candidate.txt)恢复游标 299 的 Shared。与 0029 参考的[全列](long-control-check.json)和[混合](long-candidate-check.json)结果及[组间对照](long-check.json)均为 256 个 ID 完全一致。9.667 → 9.414 t/s（−2.62%），[P95](long-gaps.jsonl) 202.174 → 211.087 ms，每输出等待 5.608 → 6.773 ms。布局保留为可选实验，未修改默认值，也未证实可持续提升。

```powershell
$d='docs/benchmark/inference-sets/records/0035-cpu-hybrid'
node "$d/gaps.cjs" control candidate > "$d/gaps.jsonl"
node tools/qwen4-compare.cjs "$d/long-control.txt" "$d/long-candidate.txt" > "$d/long-check.json"
node "$d/layout.cjs" > "$d/layout.json"
```

### 追加精度对照计划

[首轮微基准](channels.txt)中 384 和 256 个 Q8 通道的专家核吞吐相对 Q8 提升 2.91% 和 8.82%。为检验重要度分配是否优于相同字节预算的随机分配，保留全部 320 个样本和原 Q8，复测两种比例并加同预算随机组及纯 Q4_0。随机分数用 xorshift32，起始种子为 20261218 与层号乘 256 加专家编号的异或值，不随题目改变。复测与原轮分开记录。

```powershell
$d='docs/benchmark/inference-sets/records/0035-cpu-hybrid'
$b='output/cpu-0035'
$p='docs/benchmark/records/cpu-common-20261218'
$env:RUSTFLAGS='-C target-cpu=native'
$env:AIOS_CHANNEL_CAL=(Resolve-Path 'docs/benchmark/inference-sets/records/0033-cpu-switch/control.txt').Path
$env:AIOS_SPARSE_LOG=(Resolve-Path "$d/control.txt").Path
cargo test --manifest-path aios-inference/Cargo.toml --offline --features host --release --lib host::qwen4::channel::precision_control -- --ignored --exact --nocapture --test-threads=1 *> "$d/precision-control.txt"
Get-Content "$d/precision-control.txt" -Tail 14
if($LASTEXITCODE){exit 1}
```

## 通道实验结果

[原始日志](channels.txt)逐样本记录层、专家、题序、生成位置与误差。[复核脚本](channel-summary.cjs)核对样本数、轮次、中位数和最大误差，见[统计](channel-summary.json)。六个方案各遍历同一批 320 组专家。时间为每组单线程 FFN 计算，速度比为 Q8 耗时除以当前耗时。

| 实现 | μs | 速度比 | 相对 L2 | 最差样本 | 每专家载荷字节 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全 Q8 | 218.99 | 1.000 | 0 | 0 | 3346432 |
| 静态保留 448 通道 | 224.52 | 0.975 | 24.14% | 75.66% | 3346432 |
| 导引保留 448 通道 | 236.08 | 0.928 | 27.99% | 88.47% | 3381248 |
| Q8 384 + Q4 128 | 212.80 | 1.029 | 5.28% | 10.83% | 2953216 |
| Q8 256 + Q4 256 | 201.24 | 1.088 | 8.15% | 15.99% | 2560000 |
| Q8 384 + Q4 128 并导引保留 448 | 238.53 | 0.918 | 28.40% | 88.49% | 2988032 |

载荷包括权重与每专家 4096 字节的 512 项 usize 通道索引。导引路径再计入每专家 34816 字节的 Q8 小模型，层间不共享的投影各 69632 字节另计。生成投影权重所需浮点基向量、校准激活、临时掩码和分配器不计入载荷。测试过程中保留浮点基向量供生成专家模型。准备 320 组的导引和三种精度矩阵共约 7.58 秒，不含源文件读取及回放。权重字节为内存结构的有效数据量，未实测物理带宽。未生成整套混合精度模型文件。

高激活 20480 个，静态筛选命中 18989（92.72%），导引命中 18888（92.23%）。导引在第 1 与第 8 位置的平均单样本相对 L2 分别为 22.66% 和 31.24%。此处提前跳过 Gate/Up 的低分行，仍需处理被选行的分段计算和整个 Down。只有 32 个校准向量，未验证扩大校准集及跨任务泛化。该方案和联合方案均慢于全 Q8，误差偏大，不接入默认生成。混合精度独立保留供研究。误差不代表模型答题质量变化。

```powershell
$d='docs/benchmark/inference-sets/records/0035-cpu-hybrid'
node "$d/channel-summary.cjs" > "$d/channel-summary.json"
```

## 同预算复测与结论

[复测原始日志](precision-control.txt)及[逐样本复核](precision-summary.json)。[脚本](precision-summary.cjs)检查两轮 Q8、两档混合精度的样本、专家与记录的误差逐项一致。两个随机分组的实际载荷与对应重要度组相同。

| 方案 | μs | 相对 L2 | 最差样本 |
| --- | ---: | ---: | ---: |
| Q8 | 217.98 | 0 | 0 |
| 随机 Q8 384 | 214.23 | 7.35% | 17.06% |
| 重要度 Q8 384 | 213.33 | 5.28% | 10.83% |
| 随机 Q8 256 | 201.54 | 10.04% | 18.59% |
| 重要度 Q8 256 | 201.82 | 8.15% | 15.99% |
| Q4 | 180.10 | 14.38% | 23.53% |

相较同等存储预算随机分组，用校准重要度分配 Q8、Q4，在 384 和 256 档分别有 254/320 和 269/320 个样本误差更低，汇总相对 L2 降低 28.13% 和 18.81%。此次只用了一个随机种子，说明该样本上的精度分配有价值。下一步优先评估 384 个高精度通道方案在更大独立题集上的逐层误差和生成质量。还没有混合精度的整模型 t/s，不能与布局测试的 3.11% 相加。未测并发、来宾、GPU、物理内存带宽和独立问答质量。未改写本机模型，也未启用近似生成。

[无默认特性](no-default-complete.txt) 34 项、[全目标检查](check-complete.txt)、[常规 CPU](portable-complete.txt)及[原生 CPU](native-complete.txt)各 29 项、[Node](node-complete.txt) 12 项通过。常规测试忽略的 4 个本机文件诊断中，本次用专用命令串行执行了两个 channel 测试，均通过。其余两个为 0033 的历史稀疏诊断。追加随机组前的[原生测试](native-final.txt)、[常规测试](portable.txt)、[Node 测试](node.txt)、[全目标检查](check-final.txt)和[无默认特性](no-default.txt)亦保留。

```powershell
$d='docs/benchmark/inference-sets/records/0035-cpu-hybrid'
node "$d/precision-summary.cjs" > "$d/precision-summary.json"
$d='docs/benchmark/inference-sets/records/0035-cpu-hybrid'
$b='output/cpu-0035'
$p='docs/benchmark/records/cpu-common-20261218'
$man='aios-inference/Cargo.toml'
cargo test --manifest-path $man --offline --no-default-features *> "$d/no-default-complete.txt"
Get-Content "$d/no-default-complete.txt"|Select-String 'test result:|error'
cargo check --manifest-path $man --all-targets --offline --features host *> "$d/check-complete.txt";Get-Content "$d/check-complete.txt" -Tail 7;cargo test --manifest-path $man --offline --features host --lib -- host::scheduler host::q8 host::qwen4 host::guide host::generic host::adaptive host::reuse --test-threads=1 *> "$d/portable-complete.txt";Get-Content "$d/portable-complete.txt" -Tail 4
node --test tools/experiments.test.cjs tools/qwen4-summary.test.cjs *> "$d/node-complete.txt";Get-Content "$d/node-complete.txt" -Tail 10;git -c core.safecrlf=false diff --check
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --manifest-path $man --offline --release --features host --lib -- host::scheduler host::q8 host::qwen4 host::guide host::generic host::adaptive host::reuse --test-threads=1 *> "$d/native-complete.txt";Get-Content "$d/native-complete.txt" -Tail 5
node tools/experiments.cjs --check
```
