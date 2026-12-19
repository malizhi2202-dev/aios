# 0030 通用 CPU 自适应调度

接续 [0029](../0029-cpu-common/README.md)。dev 354721f 工作区，8945HX、32 GiB，纯 CPU。上次固定组合 9.055 t/s，原生 MTP 与公共前缀 10.143。以该配置为基线，考察自动选择可否避免组合退步并达到 10.5 或 15。每次一个请求。保留 8 线程、88 槽、直接读取、FP32 KV、贪心、非思考。实测已确认输出，计入探索、拒绝及回退。训练文件沿用 [0029 之前独立校准](../../../records/cpu-common-20261218/README.md) 的 522 类原型。引擎按可用能力建候选集，在实际生成阶段交错探测。每个模型实例独立统计。

从根目录执行。先用 cargo test --manifest-path aios-inference/Cargo.toml --offline --features host --release --lib -- host::scheduler host::q8 host::qwen4 --test-threads=1。使用 RUSTFLAGS=-C target-cpu=native，cargo build --manifest-path aios-inference/Cargo.toml --offline --features host --release --example qwen4 --example guide。以 AIOS_CPU_AUTO=1 运行 guide.exe check 和 0029 的 smoke.tsv 对照 80 ID，另以 AIOS_CPU_KV=fp16 复核精度风险。对比多步、专家共享、联合决策的输出及实际触发计数。通过后冻结程序，node tools/New-InferenceSet.cjs 生成 32 题，分别用 node tools/qwen4-cpu.cjs --set=FILE 64 88 运行基线和调度器，再用 qwen4-summary.cjs、qwen4-compare.cjs 汇总。无 GPU 或来宾。

## 预检与复现命令

每个实例按可用资源创建选项。每项连续测 3 次，按正反顺序测 4 轮。按总墙钟时间除以确认 ID 数，优于参考至少 3% 才替代。保留 192 次后再轮测。每题首字、预填充和只剩最后一个输出槽时不参与决策。Plain 仍维护 MTP 的移位 KV，便于随时恢复预测。Packed 在支持 VNNI 时预重排 40960 行。Joint 按原型与 MTP 的一致性及置信度仲裁。Chain 用预测隐藏状态递归尝试第二个草稿，重建真实 MTP 状态。Shared 复用两个路由共有的专家计算。Combined 组合四者。参考 Native 的置信度门槛 1.5。精度和内存上限固定。GGUF 的选项为 0、1、最多 7 个草稿。自动调度关闭时保留手动路径。每段从仓库根新 PowerShell 窗口执行。

```powershell
$d='docs/benchmark/inference-sets/records/0030-cpu-scheduler'
$b='output/auto-cpu-0030'
$env:RUSTFLAGS='-C target-cpu=native'
$man='aios-inference/Cargo.toml';cargo build --manifest-path $man --offline --features host --release --example qwen4 --example guide *> "$d/build.txt";Get-Content "$d/build.txt" -Tail 9;if($LASTEXITCODE){exit 1};Copy-Item aios-inference/target/release/examples/qwen4.exe "$b/auto.exe";Copy-Item aios-inference/target/release/examples/guide.exe "$b/guide.exe";Get-FileHash "$b/auto.exe","$b/guide.exe","output/common-cpu-v1/guide.bin","output/qwen4-q8-v1/hashes.tsv","output/qwen4-mtp-q8-v1/hashes.tsv" |Format-List > "$d/frozen.txt"
cargo test --manifest-path $man --offline --features host --release --lib -- host::scheduler host::q8 host::qwen4 host::adaptive host::guide host::generic host::reuse --test-threads=1 *> "$d/native.txt";Get-Content "$d/native.txt" -Tail 12

$d='docs/benchmark/inference-sets/records/0030-cpu-scheduler'
$b='output/auto-cpu-0030'
$p='docs/benchmark/records/cpu-common-20261218'
$env:AIOS_QWEN4_EXE="$b/auto.exe"
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_Q4_THREADS='8'
$env:AIOS_Q4_BUFFERED=$null
$env:AIOS_CPU_NO_PIN=$null
$env:AIOS_CPU_HEADER='1'
$env:AIOS_CPU_GUIDE=$null
$env:AIOS_CPU_ADAPT=$null
$env:AIOS_CPU_REBALANCE=$null
$env:AIOS_CPU_PACK_DRAFT=$null
$env:AIOS_CPU_TILE_MODE=$null
$env:AIOS_CPU_KV='fp32'
$env:AIOS_CPU_AUTO='1'
foreach($kv in 'fp32','fp16'){ $env:AIOS_CPU_KV=$kv
node tools/qwen4-cpu.cjs "--set=$p/smoke.tsv" 64 88 *> "$d/$kv.txt"
if($LASTEXITCODE){Get-Content "$d/$kv.txt" -Tail 12;exit 1}
node tools/qwen4-compare.cjs "$p/merged.txt" "$d/$kv.txt" > "$d/$kv-check.json"
Get-Content "$d/$kv-check.json" -First 5
Get-Content "$d/$kv.txt"|Select-String '^loaded_ms|^tuner_keys=.*winner=';node tools/qwen4-summary.cjs "$p/smoke.tsv" "$d/$kv.txt" > "$d/$kv.json";if($LASTEXITCODE){exit 1} };

$d='docs/benchmark/inference-sets/records/0030-cpu-scheduler'
$b='output/auto-cpu-0030'
$p='docs/benchmark/records/cpu-common-20261218'
$env:AIOS_QWEN4_EXE="$b/auto.exe"
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_Q4_THREADS='8'
$env:AIOS_Q4_BUFFERED=$null
$env:AIOS_CPU_NO_PIN=$null
$env:AIOS_CPU_HEADER='1'
$env:AIOS_CPU_GUIDE=$null
$env:AIOS_CPU_ADAPT=$null
$env:AIOS_CPU_REBALANCE=$null
$env:AIOS_CPU_PACK_DRAFT=$null
$env:AIOS_CPU_TILE_MODE=$null
$env:AIOS_CPU_KV='fp32'
$env:AIOS_CPU_AUTO='1'
$env:AIOS_CPU_BATCH='16';foreach($name in 'Qwen3-0.6B','Qwen3-4B-Instruct-2507'){& "$b/guide.exe" check "models/$name-Q4_K_M.gguf" "$p/gguf-check.tsv" "output/common-cpu-v1/$name.bin" *> "$d/$name.txt";Get-Content "$d/$name.txt" -Tail 4;if($LASTEXITCODE){exit 1}}
```

[首次 all-targets 编译检查](check1.txt)、[native 构建](build.txt)、[冻结散列](frozen.txt)和 [19 项 CPU 测试](native.txt)通过。Q8 单、双、三位置投影及同线程专家投影和原始浮点参考对照，调度器用模拟时长检查采纳收益及负载变化后回退。

## 0030-AB

同一份 d6b74b899a9e 先关后开，原生 MTP 和公共模板两侧一致。重新启动进程，无预热或主动清除系统文件缓存。首次按真实生成计时，首字后输出数除以对应时间总和。策略切换含启动探测，峰值工作集包含草稿缓存。各策略在不同 token 上执行，原始计时不能用于独立归因。题集批号和工作区标记仅保留来源，逐行单路。未测虚拟机、并发、语义质量或长上下文。

```powershell
$d='docs/benchmark/inference-sets/records/0030-cpu-scheduler'
$b='output/auto-cpu-0030'
$p='docs/benchmark/records/cpu-common-20261218'
$env:AIOS_QWEN4_EXE="$b/auto.exe"
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_Q4_THREADS='8'
$env:AIOS_Q4_BUFFERED=$null
$env:AIOS_CPU_NO_PIN=$null
$env:AIOS_CPU_HEADER='1'
$env:AIOS_CPU_GUIDE=$null
$env:AIOS_CPU_ADAPT=$null
$env:AIOS_CPU_REBALANCE=$null
$env:AIOS_CPU_PACK_DRAFT=$null
$env:AIOS_CPU_TILE_MODE=$null
$env:AIOS_CPU_KV='fp32'
$set=node tools/New-InferenceSet.cjs
if($LASTEXITCODE){exit 1}
$set | Tee-Object -FilePath "$d/set.txt"
Get-Content -Encoding utf8 $set -First 4;foreach($name in 'control','candidate'){ $env:AIOS_CPU_AUTO=if($name -eq 'candidate'){'1'}else{'0'}
node tools/qwen4-cpu.cjs "--set=$set" 64 88 *> "$d/$name.txt"
if($LASTEXITCODE){Get-Content "$d/$name.txt" -Tail 10;exit 1}
node tools/qwen4-summary.cjs $set "$d/$name.txt" > "$d/$name.json"
if($LASTEXITCODE){exit 1};Get-Content "$d/$name.json" -First 13}
node tools/qwen4-compare.cjs "$d/control.txt" "$d/candidate.txt" > "$d/compare.json";Get-Content "$d/compare.json" -First 16
```

## 冒烟及固定回归

[FP32 原始](fp32.txt) · [汇总](fp32.json) · [逐 ID](fp32-check.json) · [FP16 原始](fp16.txt) · [汇总](fp16.json) · [逐 ID](fp16-check.json)。各 80 个 ID 和旧版一致。两步预测在 FP32 的 Chain/Combined 共 6 次，4 次全中，2 次只接受第一步。Shared/Combined 合计 1132 次共享专家。两题还未完成一轮选优，9.396 和 9.891 t/s 仅是历史冒烟观测。FP16 未做质量验收，默认精度不变。

[0.6B](Qwen3-0.6B.txt) 与 [4B](Qwen3-4B-Instruct-2507.txt) 各 12 题 96 个 ID，单路贪心、自动导引、并发结果一致。每个实例完成一轮探测，最终深度上限均为 7，不能说明实际连续采纳了 7 个或吞吐更高。

首次 [v3 题集](../../0030-bc80405d33d63f72.tsv) 种子 bc80405d33d63f72。生成器对历次题目做 NFKC、大小写、空白及标点归一化去重。抽查包含园艺、摄影、图表、客服、实验设计、数据库多场景，中英文，16–64 个输出。按文件顺序发送。

[对照组](control.txt)及[汇总](control.json)。首字后 1182 个 ID 共 120.90656 秒，9.776 t/s，首字中位 2.806 秒。504 个草稿中确认 413 个，整轮 215.862 秒。公共模板复用 465 位置。

## 0030-LONG

在正式对照结束后，以本版同一二进制依次运行固定 256 输出长题。交叉核对 0029 交付程序，并核对自动组的实际选优和输出。单题无跨请求模板命中，复核长链中途被拒后的状态，单次结果仅作回归。

```powershell
$d='docs/benchmark/inference-sets/records/0030-cpu-scheduler'
$b='output/auto-cpu-0030'
$p='docs/benchmark/records/cpu-common-20261218'
$env:AIOS_QWEN4_EXE="$b/auto.exe"
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_Q4_THREADS='8'
$env:AIOS_CPU_HEADER='1'
$env:AIOS_CPU_KV='fp32'
foreach($name in 'fixed','auto'){ $env:AIOS_CPU_AUTO=if($name -eq 'auto'){'1'}else{'0'}
node tools/qwen4-cpu.cjs '请用四段话给中学生介绍计算机的内存、硬盘、处理器和缓存是怎样配合的。每段给一个具体例子。' 256 88 *> "$d/long-$name.txt"
if($LASTEXITCODE){Get-Content "$d/long-$name.txt" -Tail 5;exit 1};Get-Content "$d/long-$name.txt"| Select-String '^tuner_keys=.*winner='|ForEach-Object {$_.Line} }
node tools/qwen4-compare.cjs "$p/release-long.txt" "$d/long-fixed.txt" > "$d/long-history.json";node tools/qwen4-compare.cjs "$d/long-fixed.txt" "$d/long-auto.txt" > "$d/long-check.json";Get-Content "$d/long-check.json" -First 14
node tools/qwen4-policy-check.cjs "$d/long-auto.txt" > "$d/long-epochs.json";Get-Content "$d/long-epochs.json" -First 13
```

## 0030-AB 首测及 0030-REPEAT

[首次日志](candidate.txt) · [汇总](candidate.json) · [对照](compare.json) · [策略核对](epochs.json)。首轮 1214 ID 及停止一致。整轮 1399.896 秒，解码 0.906 t/s。题号 10 的 pos=48 实测 1180922.485 ms，其中 wait_ms=1179501.378，处于 Combined 保持期。期间控制工具也有超时重连。无法确定宿主挂起、存储或其它原因，不删此题，不作正常吞吐判断。三轮选择 Combined、Native、Native。首次 116 次两步送验中 83 次全中、22 次部分接受、11 次全拒，25,506 次共享，15 个导引参与的首步均确认。原冻结程序、相同输入及基线，另启新进程重测候选，考察等待是否复现。

```powershell
$d='docs/benchmark/inference-sets/records/0030-cpu-scheduler'
$b='output/auto-cpu-0030'
$p='docs/benchmark/records/cpu-common-20261218'
$env:AIOS_QWEN4_EXE="$b/auto.exe"
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_Q4_THREADS='8'
$env:AIOS_CPU_HEADER='1'
$env:AIOS_CPU_KV='fp32'
$set=Get-Content "$d/set.txt"
$env:AIOS_CPU_AUTO='1'
node tools/qwen4-cpu.cjs "--set=$set" 64 88 *> "$d/repeat.txt"
if($LASTEXITCODE){exit 1};node tools/qwen4-summary.cjs $set "$d/repeat.txt" > "$d/repeat.json"
node tools/qwen4-compare.cjs "$d/control.txt" "$d/repeat.txt" > "$d/repeat-check.json"
node tools/qwen4-policy-check.cjs "$d/repeat.txt" > "$d/repeat-epochs.json";Get-Content "$d/repeat-check.json" -First 16;Get-Content "$d/repeat-epochs.json" | Select-String '"winner"'
```

## 核验

在原始日志上运行 node tools/qwen4-policy-check.cjs LOG，按自动检测的可用配置核对每轮探测顺序、保留区间和切换记录。策略日志中的 msPerToken 基于每次 forward 的 ms，排除了首字、强制末步与日志打印，不替代正式的首字后墙钟指标。补充编译与测试命令如下。

```powershell
$d='docs/benchmark/inference-sets/records/0030-cpu-scheduler'
 $b='output/auto-cpu-0030'
 $man='aios-inference/Cargo.toml'
cargo test --manifest-path $man --offline --no-default-features *> "$d/no-default.txt"
Get-Content "$d/no-default.txt" | Select-String 'test result:|error'
cargo check --manifest-path $man --all-targets --offline --features host *> "$d/check-final.txt"
 Get-Content "$d/check-final.txt" -Tail 5
 cargo test --manifest-path $man --offline --features host --lib -- host::scheduler host::q8 host::qwen4 host::adaptive host::guide host::generic host::reuse --test-threads=1 *> "$d/portable.txt"
Get-Content "$d/portable.txt" -Tail 5
 node --test tools/qwen4-summary.test.cjs tools/experiments.test.cjs *> "$d/node.txt"
Get-Content "$d/node.txt" -Tail 12
git -c core.safecrlf=false diff --check
```

[无默认特性](no-default.txt) 34 项和[常规 host CPU 子集](portable.txt) 19 项通过。[全目标检查](check-final.txt)通过。[统计工具及台账测试](node.txt) 7 项通过，包含整批接受、部分接受和少报或多报 bonus 的失败测试。

## 结论

[自动组复测](repeat.txt) · [汇总](repeat.json) · [逐题比较](repeat-check.json) · [轮测核对](repeat-epochs.json)。复测保留完整 32 题。题号 10 的 pos=48 仍为 Combined、185 次未命中、接受一项，wait_ms=99.350，未重现超长等待。

| 指标 | 固定 MTP | 首次自动 | 复测自动 |
| --- | ---: | ---: | ---: |
| 单路生成 t/s | 9.776 | 0.906 | 10.004 |
| 首字中位秒 | 2.806 | 2.741 | 2.761 |
| 首字 P95 秒 | 5.186 | 5.589 | 4.969 |
| 逐 ID 间隔 P95 ms | 205.647 | 242.404 | 236.448 |
| 进程墙钟秒 | 215.862 | 1399.896 | 212.358 |
| 峰值工作集字节 | 15375638528 | 15535783936 | 15498326016 |

复测 1182 个首字后 ID 用 118.157224 秒，解码 +2.33%，24 题更快，23 题首字提前。1214 个输出 ID 及停止条件均一致。解码 short 10.233 → 10.752、brief 9.253 → 9.688、medium 10.082 → 9.794、long 9.495 → 9.828 t/s。分组按题集风格，非实际上下文长度。一次复测与原对照跨时段比较，未反序，逐 ID 长尾退步约 15%。不能证明稳定加速。

复测三个保持阶段仍是 Combined、Native、Native，选择变化两次。712 次可调前向中 252 次为探测，460 次按选优结果执行。探测和保持阶段每个确认输出分别 101.77 和 98.60 ms，内容不同，仅定位成本。两步 MTP 的 116 次分布与首次相同，83 次全中、22 次部分、11 次全拒。总共 452/567 个草稿确认，固定对照 413/504。导引参与 15 次均获确认，可能与 MTP 选择重合，不能算 15 次额外命中。Shared 与 Combined 共用 25506 次专家投影。模型选择仅用时间与确认数，不以题目、ID 或工作区决策。

[固定长题关闭](long-fixed.txt) · [开启](long-auto.txt) · [历史逐 ID](long-history.json) · [本版逐 ID](long-check.json) · [轮测](long-epochs.json)。本版先关后开 9.389 → 9.428 t/s，选中 Joint。256 输出与历史和本版对照完全相同，单次差异不足以判断提速。调度器合入主库，AIOS_CPU_AUTO=1 可选，默认关闭。未达到 10.5 或 15。下一步减少重复探测、对比匹配负载下的间隔长尾，并反序检验首轮异常。未验证所有组合、任意模型、外部问答质量或 35B 并发。
