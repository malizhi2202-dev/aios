# 0031 · CPU 调度经验与多步验证

接续 [0030](../0030-cpu-scheduler/README.md)。dev 354721f 工作区，8945HX、32 GiB、Windows 纯 CPU。前次 7 个候选共 252/712 次探测，自动组异常后复测 10.004 t/s，间隔 P95 236 ms。目标降低探测比例和读等待，验证长链、回退与重启复用。所有结果记录原始开关，首次运行和复用分开。控制使用 0030 的 d6b74b899a9e 与原有导引。Q8_0，FP32 KV，8 计算线程，88 槽，非思考，MTP、公共头、自动调度，单请求串行，不清文件缓存。

预检从根目录运行 cargo test 和 cargo build --manifest-path aios-inference/Cargo.toml --offline --release --features host --example guide --example qwen4，RUSTFLAGS=-C target-cpu=native。用 guide.exe check 复查 0.6B 和 4B 各 12 题。固定 256 token 历史题分别以 AIOS_CPU_DRAFT_MAX=3/4 及滚动预取开关核对。冻结后 node tools/New-InferenceSet.cjs 生成新题。node tools/qwen4-cpu.cjs --set=FILE 64 88 各组相同顺序。node tools/qwen4-summary.cjs、qwen4-compare.cjs、qwen4-policy-check.cjs 复查。单题和分项计数不作独立优化收益结论。

## 构建与固定回归命令

[初次检查](check.txt)提示多余 unsafe 块，去掉后[编译](build.txt)。[native CPU 子集](native.txt) 20 项全部通过，包括部分探测恢复、选优后复用、校验损坏和模型/配置不匹配。[冻结散列](frozen.txt)。各测试段使用独立环境。长题先关闭持久化，仅切换长度和滚动预取。GGUF 跨进程使用同一独立目录。

```powershell
$d='docs/benchmark/inference-sets/records/0031-cpu-reuse'
$b='output/cpu-0031'
$p='docs/benchmark/records/cpu-common-20261218'
$man='aios-inference/Cargo.toml'
$env:RUSTFLAGS='-C target-cpu=native'
cargo build --manifest-path $man --offline --features host --release --example qwen4 --example guide *> "$d/build.txt";Get-Content "$d/build.txt" -Tail 12
if($LASTEXITCODE){exit 1};Copy-Item aios-inference/target/release/examples/qwen4.exe "$b/qwen4.exe"
Copy-Item aios-inference/target/release/examples/guide.exe "$b/guide.exe"
Get-FileHash "$b/qwen4.exe","$b/guide.exe","output/auto-cpu-0030/auto.exe","output/common-cpu-v1/guide.bin","output/qwen4-q8-v1/hashes.tsv","output/qwen4-mtp-q8-v1/hashes.tsv" |Format-List > "$d/frozen.txt";cargo test --manifest-path $man --offline --release --features host --lib -- host::scheduler host::q8 host::qwen4 host::guide host::generic host::adaptive host::reuse --test-threads=1 *> "$d/native.txt"
Get-Content "$d/native.txt" -Tail 12

$d='docs/benchmark/inference-sets/records/0031-cpu-reuse'
$b='output/cpu-0031'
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
$env:AIOS_CPU_POLICY_DIR='off';foreach($name in 'three','four','rolling'){ $env:AIOS_CPU_DRAFT_MAX=if($name -eq 'three'){'3'}else{'4'}
$env:AIOS_CPU_ROLLING=if($name -eq 'rolling'){'1'}else{'0'}
node tools/qwen4-cpu.cjs '请用四段话给中学生介绍计算机的内存、硬盘、处理器和缓存是怎样配合的。每段给一个具体例子。' 256 88 *> "$d/$name.txt"
if($LASTEXITCODE){Get-Content "$d/$name.txt" -Tail 6;exit 1}
node tools/qwen4-compare.cjs "$p/release-long.txt" "$d/$name.txt" > "$d/$name-check.json"
if($LASTEXITCODE){exit 2}
node tools/qwen4-policy-check.cjs "$d/$name.txt" > "$d/$name-epochs.json"
if($LASTEXITCODE){exit 3};Get-Content "$d/$name-check.json" -First 13
Get-Content "$d/$name.txt"|Select-String 'winner='|ForEach-Object {$_.Line}}

$d='docs/benchmark/inference-sets/records/0031-cpu-reuse'
$b='output/cpu-0031'
$p='docs/benchmark/records/cpu-common-20261218'
$env:AIOS_CPU_POLICY_DIR="$b/gg";$env:AIOS_CPU_AUTO='1'
$env:AIOS_CPU_BATCH='16';foreach($m in 'Qwen3-0.6B','Qwen3-4B-Instruct-2507'){foreach($i in 1,2){& "$b/guide.exe" check "models/$m-Q4_K_M.gguf" "$p/gguf-check.tsv" "output/common-cpu-v1/$m.bin" *> "$d/$m-$i.txt";Get-Content "$d/$m-$i.txt" -Tail 3;if($LASTEXITCODE){exit 1}}}
```

## 0031-AB 正式对照

原程序和新程序在出题前冻结。每组独立进程，先 0030、后 0031 空策略目录、再 0031 同目录。首次 0031 运行不使用长题或 GGUF 得出的策略，复用组使用同一组题验证重启，策略文件不保存题目、token、隐藏向量或答案。手动参数保持一致。新版本默认每种策略探测 6 次，正序逆序各 3 次，保持期 384 次，初始游标来自上次完成的请求。对照程序忽略新开关。无系统缓存清理，顺序效应需单独说明。输入顺序按文件每行单独发送，batch/workspace 保留来源标签。读线程 24，计算线程 8，硬件和峰值内存以日志核对。正式指标包括验证和回退，以除首字外的确认 ID 数除以相应墙钟总秒数。进程总耗时也包括启动和保存策略。统计脚本保留旧版支持。

```powershell
$d='docs/benchmark/inference-sets/records/0031-cpu-reuse'
$b='output/cpu-0031'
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
$env:AIOS_CPU_POLICY_DIR="$b/bench"
if(Test-Path "$b/bench"){throw "expected new history directory"}
$set=node tools/New-InferenceSet.cjs
if($LASTEXITCODE){exit 1}
$set|Tee-Object -FilePath "$d/set.txt"
Get-Content -Encoding utf8 $set -First 4;foreach($name in 'control','cold','warm'){ $env:AIOS_QWEN4_EXE=if($name -eq 'control'){'output/auto-cpu-0030/auto.exe'}else{"$b/qwen4.exe"}
node tools/qwen4-cpu.cjs "--set=$set" 64 88 *> "$d/$name.txt"
if($LASTEXITCODE){Get-Content "$d/$name.txt" -Tail 6
exit 1}
if($name -ne 'control'){Get-FileHash "$b/bench/*.policy"|Format-List > "$d/$name-policy.txt"
node tools/qwen4-compare.cjs "$d/control.txt" "$d/$name.txt" > "$d/$name-check.json"
if($LASTEXITCODE){exit 2};Get-Content "$d/$name-check.json" -First 16};node tools/qwen4-summary.cjs $set "$d/$name.txt" > "$d/$name.json";if($LASTEXITCODE){exit 3};node tools/qwen4-policy-check.cjs "$d/$name.txt" > "$d/$name-epochs.json"
if($LASTEXITCODE){exit 4};Get-Content "$d/$name.json" -First 10}
```

## 固定回归结果

| 配置 | 生成 t/s | 平均显式等待读取 ms/ID | 探测后持有 | 归档 |
| --- | ---: | ---: | --- | --- |
| 上限三步 | 8.772 | 8.488 | Shared | [原始](three.txt) · [逐 ID](three-check.json) · [调度](three-epochs.json) |
| 上限四步 | 9.169 | 8.455 | Joint | [原始](four.txt) · [逐 ID](four-check.json) · [调度](four-epochs.json) |
| 上限四步并滚动预读 | 9.301 | 8.531 | Native | [原始](rolling.txt) · [逐 ID](rolling-check.json) · [调度](rolling-epochs.json) |

每组与 0029 交付程序 256 个 ID 及停止一致。首字后 255 步共 5834 次未命中，三次都仅有一个三步草稿，全部接受。四步上限在此题未触发。滚动预读新增 29 次，均值未降低，因持有策略不同不能按单题判断优化收益。

[0.6B 首次](Qwen3-0.6B-1.txt) · [复用](Qwen3-0.6B-2.txt) · [4B 首次](Qwen3-4B-Instruct-2507-1.txt) · [复用](Qwen3-4B-Instruct-2507-2.txt)。同一目录产生两个独立的 144 字节策略文件。各次 12 题 96 ID 均通过，首次选中深度上限分别为 1 和 7，再启动 history=true，完成轮数均为 0，保持首次策略。

正式 [v3 题集](../../0031-34304ffda5025277.tsv) 首次种子 34304ffda5025277。沿用生成器的跨题集 NFKC、标点、空白及大小写归一化去重。抽查展览、阅读、英文出行等场景，16 至 64 个输出。

[0030 对照](control.txt) · [汇总](control.json) · [策略](control-epochs.json)。初次 9.390 t/s，1210 个输出，1178 个首字后 ID 用 125.451 秒，探索 252/700。含两个超过 1 秒的步骤，未删除。

## 0031-DEEP 边界诊断

固定长题未触发四步，增加一条可预测的计数序列验证四个候选同批送验。每个程序为独立进程，128 个 ID，关闭持久化。保留无预测贪心作为逐 ID 参考，另对比是否滚动预取。该序列只用于测试边界，不代表普通回答的速度。不改变置信度阈值，不用题面指定输出或策略。

```powershell
$d='docs/benchmark/inference-sets/records/0031-cpu-reuse'
$b='output/cpu-0031'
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
$env:AIOS_CPU_DRAFT_MAX='4';foreach($variant in 'plain','no-roll','deep'){ if($variant -eq 'plain'){$env:AIOS_Q4_MTP=$null;$env:AIOS_CPU_GUIDE=$null;$env:AIOS_CPU_AUTO='0'}else{$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1';$env:AIOS_CPU_GUIDE='output/common-cpu-v1/guide.bin';$env:AIOS_CPU_AUTO='1'}
$env:AIOS_CPU_ROLLING=if($variant -eq 'deep'){'1'}else{'0'}
node tools/qwen4-cpu.cjs '请依次写出从1到100的整数，每个数字之间用英文逗号加一个空格分隔。只输出数列，不要解释。' 128 88 *> "$d/$variant.txt";if($LASTEXITCODE){exit 1};if($variant -ne 'plain'){node tools/qwen4-compare.cjs "$d/plain.txt" "$d/$variant.txt" > "$d/$variant-check.json"
if($LASTEXITCODE){exit 2};node tools/qwen4-policy-check.cjs "$d/$variant.txt" > "$d/$variant-epochs.json";if($LASTEXITCODE){exit 3};Get-Content "$d/$variant-check.json" -First 12
Get-Content "$d/$variant.txt" |Select-String 'attempted=4' |Measure-Object}}
```

## 0031 首次实测

[原始输出](cold.txt) · [统计](cold.json) · [对照](cold-check.json) · [探测和保持](cold-epochs.json) · [持久化散列](cold-policy.txt)。首次 10.154 t/s，首字后 1178 个输出用 116.018 秒，较旧版同题 +8.13%，23 题更快，1210 个 ID 和停止条件不变。两轮选中 Native、Combined。探测 84/670 次为 12.54%。41 次四步验证中全中 21 次、部分 17 次、全拒 3 次，三步 20 次中全中 10、部分 6、全拒 4。新增滚动预取 4176 次。总时间 208.333 秒，峰值 15663788032 字节。P95 逐 ID 间隔 268.149 ms，高于对照 245.614 ms。

复用组以相同散列的程序重新启动。启动行 history=true cursor=244 initial=Combined，恰好是上次 670 次减去一个完整周期 426 次。文件为 272 字节，使用专用目录 output/cpu-0031/bench。缓存读取和保存失败不影响验证或输出。模型匹配使用权重清单与配置、导引负载摘要、CPU 标识、线程和有关配置；不保存问题或答案。训练与评测分离，不把本次策略写入默认目录。

## 重启和结论

[重启原始](warm.txt) · [统计](warm.json) · [对照](warm-check.json) · [轮测](warm-epochs.json) · [策略散列](warm-policy.txt)。先沿用 Combined 182 次，再探测 42 次，选回 Combined 357 次。首字后 1178 个 ID 共 115.054 秒，22 题生成更快、24 题首字更早。32 题全部 1210 ID 及停止条件均和 0030 一致。

| 指标 | 0030 | 0031 首次 | 0031 重启 |
| --- | ---: | ---: | ---: |
| 单路解码 t/s | 9.390 | 10.154 | 10.239 |
| 探测/可调前向 | 252/700 | 84/670 | 42/581 |
| 探测比例 | 36.0% | 12.54% | 7.23% |
| 首字中位秒 | 2.972 | 2.741 | 2.633 |
| 首字 P95 秒 | 5.083 | 4.754 | 5.456 |
| 逐 ID 间隔 P95 ms | 245.614 | 268.149 | 322.000 |
| 显式等待读取 ms/确认 ID | 12.469 | 11.952 | 11.932 |
| 专家读取 MiB/确认 ID | 112.60 | 112.39 | 114.09 |
| 峰值工作集 GiB | 14.456 | 14.588 | 14.601 |
| 总耗时秒 | 222.510 | 208.333 | 206.883 |
| short t/s | 9.590 | 10.490 | 10.483 |
| long t/s | 9.006 | 10.045 | 10.153 |
| brief t/s | 9.183 | 9.463 | 9.605 |
| medium t/s | 9.765 | 10.523 | 10.618 |

风格分组来自题集。重启组三步 56 次，全中 28、部分 22、全拒 6；四步 85 次，全中 32、部分 39、全拒 14。重启额外预读 9953 次。相对旧版生成 +9.04%，相对首次 +0.84%，同题固定顺序仅各一次，缓存冷热、系统负载和策略选择会影响结果，不能拆分因果。新预读只处理第三至第五个位置，按真实路由交替复用空闲的两组读通道，不增加读线程数。均值下降但读取量和尾延迟增加，尚未证明稳定减少 SSD 等待。自动模式保留可选，未达到 10.5 或 15 t/s。未测外部问答质量、不同机器实迁、来宾、GPU、并发或反序。下一步将尾延迟和无效草稿成本加入选优。

## 计数序列及交付检查

[不预测](plain.txt) 9.076 t/s。[不滚动](no-roll.txt)的[逐 ID](no-roll-check.json)与[策略](no-roll-epochs.json)记录 13.096 t/s。[滚动预取](deep.txt)的[逐 ID](deep-check.json)与[策略](deep-epochs.json)记录 13.531 t/s。两组均选 Combined，四步验证 14 次全部采纳，128 ID 与无预测贪心一致。每组专家未命中 1660 次，滚动组额外发起 443 次预读，首字后 127 个 ID 等待均值从 5.551 降到 4.418 ms。该结果仅限重复性数列，不能推断通用速度。

[无默认特性](no-default.txt) 34 项、[常规 host CPU](portable.txt) 20 项、[全目标检查](check-final.txt)、[Node](node.txt) 8 项通过。历史调度日志继续可解析，新增三四步的完整和部分接受测试。

```powershell
$d='docs/benchmark/inference-sets/records/0031-cpu-reuse'
$b='output/cpu-0031'
$p='docs/benchmark/records/cpu-common-20261218'
$man='aios-inference/Cargo.toml'
cargo test --manifest-path $man --offline --no-default-features *> "$d/no-default.txt"
Get-Content "$d/no-default.txt"|Select-String 'test result:|error'
cargo check --manifest-path $man --all-targets --offline --features host *> "$d/check-final.txt";Get-Content "$d/check-final.txt" -Tail 7;cargo test --manifest-path $man --offline --features host --lib -- host::scheduler host::q8 host::qwen4 host::guide host::generic host::adaptive host::reuse --test-threads=1 *> "$d/portable.txt";Get-Content "$d/portable.txt" -Tail 4
node --test tools/experiments.test.cjs tools/qwen4-summary.test.cjs *> "$d/node.txt";Get-Content "$d/node.txt" -Tail 10;git -c core.safecrlf=false diff --check
```
