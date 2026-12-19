# 0033 CPU 策略快速复评与读取重叠

2026-12-18，Windows，dev 354721f 工作区。沿用 [0032](../0032-cpu-latency/README.md) 主库宿主路径与同一份 CPU 权重。上轮重启后[长回答](../0032-cpu-latency/long-candidate-epochs.json)在 Chain 保持期内完成了 133 次调用，之后只完成 35 次探测，就结束了回答，9.627 → 8.918 t/s，P95 189.6 → 238.0 ms。计划在保持期内根据短窗口的采纳、成本和超时情况调整是否延伸预测。将批量共享专家计算移到首位置缺失读取发起之后，尝试隐藏等待。

基线为 0032 冻结程序，候选为 0033。8945HX、32 GB、35B Q8_0，FP32 KV、8 线程、88 槽、纯 CPU 单路、MTP 和导引、公共模板、滚动预读、240 ms 软目标。冻结后生成 32 题，按原顺序分别从空策略运行。重启时复制原策略，逆序运行同一 256 token 长题，检查与 0029 的 ID、停止原因、耗时与输出间隔。组合测试无法区分单项贡献。

## 从仓库根执行

```powershell
New-Item -ItemType Directory output/cpu-0033
$d='docs/benchmark/inference-sets/records/0033-cpu-switch'
$b='output/cpu-0033'
$p='docs/benchmark/records/cpu-common-20261218'
$man='aios-inference/Cargo.toml'
$env:RUSTFLAGS='-C target-cpu=native'
cargo build --manifest-path $man --offline --features host --release --example qwen4 --example guide *> "$d/build.txt";Get-Content "$d/build.txt" -Tail 12
if($LASTEXITCODE){exit 1};Copy-Item aios-inference/target/release/examples/qwen4.exe "$b/qwen4.exe"
Copy-Item aios-inference/target/release/examples/guide.exe "$b/guide.exe"
Get-FileHash "$b/qwen4.exe","$b/guide.exe","output/cpu-0032/qwen4.exe","output/common-cpu-v1/guide.bin","output/qwen4-q8-v1/hashes.tsv","output/qwen4-mtp-q8-v1/hashes.tsv" |Format-List > "$d/frozen.txt";cargo test --manifest-path $man --offline --release --features host --lib -- host::scheduler host::q8 host::qwen4 host::guide host::generic host::adaptive host::reuse --test-threads=1 *> "$d/native.txt"
Get-Content "$d/native.txt" -Tail 12

$d='docs/benchmark/inference-sets/records/0033-cpu-switch'
$b='output/cpu-0033'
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
$env:AIOS_QWEN4_EXE=if($name -eq 'control'){'output/cpu-0032/qwen4.exe'}else{"$b/qwen4.exe"}
node tools/qwen4-cpu.cjs "--set=$set" 64 88 *> "$d/$name.txt"
if($LASTEXITCODE){Get-Content "$d/$name.txt" -Tail 6
exit 1}
Get-FileHash "$b/$name/*.policy"|Format-List > "$d/$name-policy.txt"
if($name -ne 'control'){ node tools/qwen4-compare.cjs "$d/control.txt" "$d/$name.txt" > "$d/$name-check.json"
if($LASTEXITCODE){exit 2};Get-Content "$d/$name-check.json" -First 16};node tools/qwen4-summary.cjs $set "$d/$name.txt" > "$d/$name.json";if($LASTEXITCODE){exit 3};node tools/qwen4-policy-check.cjs "$d/$name.txt" > "$d/$name-epochs.json"
if($LASTEXITCODE){exit 4};Get-Content "$d/$name.json" -First 10}

$d='docs/benchmark/inference-sets/records/0033-cpu-switch'
$b='output/cpu-0033'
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
foreach($name in 'candidate','control'){ $env:AIOS_QWEN4_EXE=if($name -eq 'control'){'output/cpu-0032/qwen4.exe'}else{"$b/qwen4.exe"}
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

## 版本与执行

[构建记录](build.txt)与[SHA-256](frozen.txt)对应 0032 程序 4be917e92dcf 和 0033 程序 f46d0f068ee7。同一主干、MTP 与导引文件。原生 [24 项主机测试](native.txt)通过。冻结后首次生成 [0033 题集](../../0033-4b09bbd4a12b4761.tsv)，v3 种子 4b09bbd4a12b4761，抽查包含吊兰特点、诗歌讨论、英文重阳节问题、散点图和故事创作。按文件原顺序执行，保留每题上限，批次和工作区仅作为元数据。

保持阶段按 8 次有提议的验证为一组。单步时至少采纳 7 次且最多 1 次超过软目标，会尝试多步。多步时若采纳不足三分之二、有至少 3 次超时、或每确认 ID 成本比近期单步高 5% 以上且存在拒绝，则回到单步。原长链策略连续 3 窗口受限后可重新尝试。原有的草稿置信门、耗时控制和输出空间检查继续生效。预填充、固定末步、Plain 和探测不参与快速复评。短期窗口仅在内存保存，新一轮探测清空。每步的 extend 对应当前是否允许延伸，shift 为下一次调整方向。探测顺序、获胜策略与持久化游标独立校验。

共享投影只在调用需要的首位置专家读取已派发后启动，后续位置依序取用，未增加读线程。该改动只覆盖批量共享路径。输出吞吐为去掉每题首字后的总生成数除以解码总时间。间隔 P95 包含同批后续 ID 的零间隔，另记录按批次返回的 P95。

## 对照组结果

[原始输出](control.txt)、[汇总](control.json)、[调度日志](control-epochs.json)、[策略摘要](control-policy.txt)。32 题共 1157 个输入 ID，单题 26–51，输入加上限最大 111。首个请求无模板命中，共复用 465 个模板位置。1248 个输出均到原上限，去首字后 1216 个 ID，生成 9.898 t/s，首字中位数 2.926 秒。两轮依次保留 Packed 和 Combined。实际启动参数为 direct=true、wide=true、8 线程、88 槽、MTP、导引 522 类、40960 行 VNNI、FP32 KV、adaptive=false、prefix=true、auto=true、四步上限、rolling=true、latency_ms=240、history=false，两组一致。新版另有 fast=true。

## 同题结果

[候选日志](candidate.txt)、[汇总](candidate.json)、[逐题对照](candidate-check.json)、[调度与切换](candidate-epochs.json)、[策略摘要](candidate-policy.txt)和[间隔](gaps.jsonl)。复算间隔用 `node "$d/gaps.cjs" control candidate > "$d/gaps.jsonl"`。32 题 1248 ID、停止位置与输入完全一致。新版 26 题生成更快，20 题首字更快。两轮选择 Packed 和 Native。保持阶段 15 次允许延伸、13 次切回单步，329 次调用在原单步策略下允许延伸，含未产生草稿的调用。另由原置信和延迟门分别截短 2 和 112 次。深度 2、3、4 分别验证 119、11、2 次，全中 84、8、2 次。原版与新版各自只有一个方向的一次新题运行，不能消除缓存和负载波动。

| 指标 | 0032 | 0033 |
| --- | ---: | ---: |
| 单路 t/s | 9.898 | 10.253 |
| 达到 10 t/s 的题数 | 14 | 16 |
| 单题范围 t/s | 7.851–12.205 | 8.365–12.566 |
| 解码秒 / 全程秒 | 122.857 / 218.109 | 118.601 / 213.849 |
| 首字中位 / P95 秒 | 2.926 / 5.253 | 2.893 / 5.138 |
| 输出间隔 P50 / P95 / P99 ms | 115.120 / 233.045 / 312.550 | 112.054 / 232.387 / 295.334 |
| 按批返回 P95 / 最大 ms | 253.902 / 432.589 | 246.666 / 432.098 |
| 超过 240 / 300 ms | 50 / 17 | 44 / 11 |
| 调用 / 主干实际评估位置 | 742 / 1331 | 723 / 1338 |
| 预测采纳 / 提议 | 474 / 589 | 493 / 615 |
| 滚动预读 / 每输出平均等待 ms | 2251 / 12.602 | 2987 / 12.256 |
| 每输出 MoE ms | 44.006 | 43.617 |
| 峰值工作集 GiB / CPU 秒 | 14.564 / 1231.687 | 14.579 / 1212.812 |

| 每组 8 题 | 旧 / 新 t/s | 旧 / 新间隔 P95 ms |
| --- | ---: | ---: |
| short | 10.137 / 10.333 | 233.5 / 235.7 |
| long | 10.075 / 10.441 | 243.2 / 241.6 |
| brief | 9.378 / 9.866 | 255.0 / 228.3 |
| medium | 9.991 / 10.350 | 205.8 / 217.7 |

单路联合吞吐 +3.59%，P95 只减少 0.658 ms，短问 P95 略升。单项读取重叠没有隔离对照。未测 SSD 物理流量、并发、来宾、外部质量、GPU 或跨机器表现。

## 重启与长回答

[0032 长题](long-control.txt)和[0033 长题](long-candidate.txt)均为 history=true。两版与 0029 的 256 个 ID 和停止完全相同，见[旧版核对](long-control-check.json)、[新版核对](long-candidate-check.json)。[0032](long-control-epochs.json)从 294 恢复 Combined，[0033](long-candidate-epochs.json)从 275 恢复 Native。新版在完整选型结束前两次延伸、两次恢复单步，39 个调用获得延伸许可。[长题间隔](long-gaps.jsonl)显示解码 9.505683 → 9.505440 t/s（−0.003%，实质持平），P95 226.799 → 216.760 ms，P99 308.501 → 262.653 ms，最长 403.537 → 356.886 ms，每输出平均专家等待 9.285 → 9.858 ms。长题等待上升。策略初值不同，未复现两版同从 Chain 启动的情形，无法认定上次退步彻底修复。

## 决定

保持可选自动调度入口。在本机首次同题对照时生成更快、长题大致持平，未到 10.5 或 15 t/s。后续需在相同保持策略起点及多次反序下测长短转换和读取等待。另见[稀疏度与降维诊断](../0033-cpu-sparse/README.md)，该诊断仅编入测试程序。

## 最终检查

[无默认特性](no-default.txt) 34 项、[全目标检查](check-final.txt)、[常规主机](portable.txt)与[原生 CPU](native-with-sparse.txt)各 25 项、[Node](node.txt) 10 项通过。两个本机模型诊断使用专门命令执行。基准冻结后新增的权重诊断和采集逻辑均为 cfg(test)，不改变发布推理路径。

```powershell
$d='docs/benchmark/inference-sets/records/0033-cpu-switch'
$b='output/cpu-0033'
$p='docs/benchmark/records/cpu-common-20261218'
$man='aios-inference/Cargo.toml'
cargo test --manifest-path $man --offline --no-default-features *> "$d/no-default.txt"
Get-Content "$d/no-default.txt"|Select-String 'test result:|error'
cargo check --manifest-path $man --all-targets --offline --features host *> "$d/check-final.txt";Get-Content "$d/check-final.txt" -Tail 7;cargo test --manifest-path $man --offline --features host --lib -- host::scheduler host::q8 host::qwen4 host::guide host::generic host::adaptive host::reuse --test-threads=1 *> "$d/portable.txt";Get-Content "$d/portable.txt" -Tail 4
node --test tools/experiments.test.cjs tools/qwen4-summary.test.cjs *> "$d/node.txt";Get-Content "$d/node.txt" -Tail 10;git -c core.safecrlf=false diff --check
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --manifest-path $man --offline --release --features host --lib -- host::scheduler host::q8 host::qwen4 host::guide host::generic host::adaptive host::reuse --test-threads=1 *> "$d/native-with-sparse.txt";Get-Content "$d/native-with-sparse.txt" -Tail 5
node tools/experiments.cjs --check
```
