# 0036 导引混合精度整模型单路对照

2026-12-18，dev 354721f 工作区，Windows 8945HX 32 GB。接续 [0035](../0035-cpu-hybrid/README.md) 的专家核结果。改为保留全部通道，试验 320 常驻 Q8、128 常驻 Q4 和 64 导引切换。用 0033 前四题的 32 个位置校准，冻结后新出题，检查实际文本、停止原因、首字与解码速度是否到 12 t/s。控制组全 Q8，固定组 384 Q8，导引组按输入切换。各组相同 8 线程、88 槽、FP32 KV、自动 MTP、共享头、行布局、独立调度历史，纯 CPU。候选只接主模型路由专家，MTP 权重保持 Q8。默认配置不变。

## 准备
在仓库根目录用 PowerShell 运行以下命令，输出到新目录。校准日志见 [pack.txt](pack.txt)。

```powershell
$d='docs/benchmark/inference-sets/records/0036-cpu-guided'
$b='output/cpu-0036'
$q='aios-inference/src/host/qwen4'
New-Item -ItemType Directory $b
$env:RUSTFLAGS='-C target-cpu=native'
$env:AIOS_CHANNEL_CAL=(Resolve-Path 'docs/benchmark/inference-sets/records/0033-cpu-switch/control.txt').Path
$env:AIOS_PACK_GUIDED="$((Resolve-Path $b).Path)/mixed"
cargo test --manifest-path aios-inference/Cargo.toml --offline --release --features host --lib channel::guided::pack_all -- --ignored --nocapture --test-threads=1 *> "$d/pack.txt"
```

## 生成对照

```powershell
$env:RUSTFLAGS='-C target-cpu=native'
rustfmt +stable-x86_64-pc-windows-gnu --edition 2024 "$q/mod.rs"
cargo build --manifest-path aios-inference/Cargo.toml --offline --features host --release --example qwen4 *> "$d/build.txt";Get-Content "$d/build.txt" -Tail 12
if($LASTEXITCODE){exit 1}
Copy-Item aios-inference/target/release/examples/qwen4.exe "$b/qwen4.exe"
Get-FileHash "$b/qwen4.exe","output/common-cpu-v1/guide.bin","output/qwen4-q8-v1/hashes.tsv","output/qwen4-mtp-q8-v1/hashes.tsv","tools/New-InferenceSet.cjs","$q/*.rs","$q/channel/guided.rs" |Format-List > "$d/frozen.txt"
$set=node tools/New-InferenceSet.cjs
$set > "$d/set.txt"
Get-Content -Encoding utf8 $set -First 3
& "$d/run.ps1"
```

[源码和程序摘要](frozen.txt)，[构建](build.txt)，[权重清单](mixed-hashes.tsv)，[输入摘要](inputs.txt)，[正式新题](../../0036-2e89d7337b82c6a7.tsv)，[全部运行命令](run.ps1)。沿用 v3 生成器及原始上限，顺序为 control、guided、fixed。每组重启进程，无额外预热。首题冷，后续可共享系统头和专家缓存。题集的 batch 与 workspace 是元数据，当前入口逐题串行，互不继承对话。贪心、关闭思考，主模型以验证后的实际输出数计速，汇总采用各题去首 token 后合计数量除以对应时间总和。记录首次运行，不作稳定提速断言。

质量按同一上限下实际可见内容审阅。预先按题目明确的内容、语言、数量和格式要求判定。核心要点正确且满足请求为通过，只答部分或截断遗漏要求为部分，关键结果错误、无关或格式不可用为失败。末尾不完整但已满足要求可通过，EOS 与截断另计。短上限会妨碍评价，另用带确定答案的核查题验证。


## 独立质量核查

[手工出题](quality.tsv)，[评分程序及标准答案](quality.cjs)，[冻结记录](qa-frozen.txt)，[运行命令](check.ps1)。在程序冻结之后编写，16 道封闭题，各题不继承对话，上限 32。检查和历史 Windows 宿主题集的规范化去重。去掉末尾 EOS 标记和首尾空白后严格比较，保留错例、截断和格式差异。该组按固定、导引、Q8 逆序运行，不与性能集拼接。

```powershell
node "$d/quality.cjs" --check
Get-FileHash "$d/quality.cjs","$d/quality.tsv","$d/check.ps1" | Format-List > "$d/qa-frozen.txt"
& "$d/check.ps1"
```

## 实现和限制

主模型每层用 32 维校准基底。用 Gate 和 Up 两个回归头预测激活，以校准激活平方和乘 Down 列平方和对每个专家的 512 个通道排序。前 320 条为 Q8，后 128 条用 Q4，中间 64 条存双份。运行时用当前输入投影预测中间组归一化激活能量，达到该专家校准中位阈值则三矩阵一同选 Q8，否则一同选 Q4。没有丢弃通道。固定组同一份文件始终选 Q8 分支，通道数和 0035 的 384 档一致，但分组求和与 Q4 编组可能不同。标量、缺页后并行和推测验证共用相同的分组语义。推测时每个位置独立选精度，当前混合路径逐位置执行专家核，仍可复用已载入的权重。

[打包日志](pack.txt)记录 40 层 10240 个专家，含校准共 122.31 秒。直接读取的 Gate/Up 与 Down 合计 3170304 字节/专家，相对 Q8 的 3342336 字节只减少 5.15%。原因是切换组两份权重都会读入，计算时只使用一份。导引参数另占每层 69632 字节投影和每专家 4356 字节，全部启动时载入。统计读取量是按请求数乘权重字节估计，未测物理内存带宽。切换计数覆盖未缓存输入、正常生成和已计算但未采纳的预测位置，不含 MTP 模块本身。缓存签名检查模型配置、分词器、原 Q8 权重清单以及专用格式版本，检查分层文件长度。只使用可信本地文件，不在加载时重算每个大文件的散列。


## 截断复测的选择

首次导引组跑到第 18 题时，已看到 ID 3 在 48 token 内只安排了一次休息。指定原 ID 3、24、31 原文复测，分别检查阅读与两次休息合计 90 分钟、均值 22 及含义、带邮编的有效 JSON。统一改为 256 token。导引和 Q8 各自从新进程开始，缓存和自动策略历史重新积累，顺序不同于首次。仅诊断相同题面，不与首测合并，不用于纠正首测分数。

```powershell
& "$d/long.ps1"
```


## 原始数据与验算

| 路径 | 首次生成 | 统计 | 调度阶段 | 独立核查 |
| --- | --- | --- | --- | --- |
| 全 Q8 | [原始](control.txt) | [统计](control.json) | [调度](control-epochs.json) | [原始](check-control.txt) |
| 动态 | [原始](guided.txt) | [统计](guided.json) | [调度](guided-epochs.json) | [原始](check-guided.txt) |
| 固定 | [原始](fixed.txt) | [统计](fixed.json) | [调度](fixed-epochs.json) | [原始](check-fixed.txt) |

[逐题三组并排](comparison.json)含完整文本、上限、停止原因、前缀相同的 token 数和各题速度。[对照脚本](compare.cjs)核对请求 ID 序列、校准输入隔离、调度历史和开关。[独立核查结果](quality.json)单列错题。[加长题](long.tsv)的 [Q8 日志](long-control.txt) 和 [导引日志](long-guided.txt) 单列。

```powershell
node "$d/compare.cjs" > "$d/comparison.json"
node "$d/quality.cjs" > "$d/quality.json"
```


## 单路实测

| 模式 | 输出 token | 解码 t/s | 首字中位秒 | 间隔 P95 毫秒 | 主模型专家阶段毫秒/输出 | 等待读取毫秒/输出 | 估计 MiB/输出 | 峰值 GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8 | 1197 | 10.120 | 2.898 | 235.90 | 41.55 | 10.90 | 111.08 | 14.60 |
| 导引 | 1201 | 10.324 | 2.585 | 225.75 | 41.69 | 8.46 | 108.60 | 14.09 |
| 固定 | 1210 | 10.475 | 2.566 | 229.03 | 41.42 | 8.49 | 110.68 | 14.05 |

导引比 Q8 快 2.02%，比固定慢 1.44%。固定比 Q8 快 3.51%。分别有 2、2、3 道题单题解码达到 12 t/s，整体都未达到。导引 21 题比 Q8 快，固定 22 题比 Q8 快。短、长、简短英文、中等四组导引分别为 10.20、9.96、10.15、11.05 t/s。等待是专家阶段的一部分，不能把两列相加。实际读取估计仍受缓存缺失、预读和预测采纳影响。每组不同进程单次顺序跑，调度策略与输出发生变化，温度和频率未控，不能把小差异归因于单一算子。

动态组可切换的 64 条通道一共选择 Q4 171733 次、Q8 473707 次，选择 Q4 的比例为 26.61%。固定组 0 次 Q4、645760 次 Q8。生成的独立目录共 32511312535 字节，原始权重及旧缓存未修改。

三组均只在 ID 2、23 自然停止，另 30 题到达上限。导引与 Q8 有 5 题 token 完全一致，固定与 Q8 有 3 题完全一致。具体文本见[逐题记录](comparison.json)，[按要求审阅](review.md)完整通过 Q8 11、导引 10、固定 9。相对 Q8，两种混合组都在 ID 3、8 退步，ID 28 改善。固定还在 ID 19 改用英文。这里反映的是短预算下的完成度，不等于完整回答的通用准确率。


## 核查题结果

按预先固定的严格评分，Q8 为 8/16，导引为 6/16，固定为 8/16。达到上限的题数分别为 2、1、2。相对 Q8，导引新增失败 ID 7、8、11，改善 ID 14。固定新增失败 8、11，改善 9、14。题号为 [quality.tsv](quality.tsv) 内的独立编号，逐题原文及判定见 [quality.json](quality.json)。

以下为事后按可见内容的补充复核，只要有明确正确结论即算给出了答案，忽略 Markdown、标点或附加解释。未展示最终结论单列。严格成绩不作变化。

| 版本 | 可见正确 | 明确答错 ID | 未给结论 ID |
| --- | ---: | --- | --- |
| Q8 | 13/16 | 3 | 2、14 |
| 导引 | 12/16 | 3、7、11 | 2 |
| 固定 | 14/16 | 3、11 | 无 |

三组均将中位数 5 答为 3。ID 7 的 CABACBBA 有 3 个 B，导引答成 4，Q8 和固定均正确。ID 11 周五的十天后为周一，两个混合组均答周三。ID 8 两个混合组交集正确但多写说明。ID 14 两个混合组答出 96，Q8 在给出答案前被截断。固定组 ID 2、15 虽被截断，首句已给出正确结论。只有 16 道题，未对广泛任务准确率作外推。


## 加长复测与决定

[加长复核](check-long.txt)中，Q8 汇总解码 10.653 t/s，导引 10.347 t/s。ID 3 的 Q8 在 53 token 自然结束，40 分钟阅读、10 分钟休息、30 分钟阅读、10 分钟休息。导引在 94 token 自然结束，主方案阅读 40、休息 10、阅读 40，备选也只有一次休息。没有因放宽长度而消除遗漏。两组 ID 24 均算出均值 22 并解释异常值的影响，均在拓展说明时截断。两组 ID 31 自然结束且例子都能解析出 4 条带邮编的记录，未验证邮编是否真实对应地址。

主引擎保留显式实验入口，默认仍为 Q8。未达到 12 t/s，导引带来内容退步，固定组也有独立退步。未验证并发、其他模型、GPU 或来宾。后续应先验证对量化敏感的层回退 Q8，减少切换组双份读取，再做独立新题与同题反序回归。通道打包通过显式离线测试入口完成，生成用主引擎。冻结之后 guided.rs 仅追加了条件编译的双分支单测，因调度历史键包含源码字节，重编译时会使用新键。本轮各组均使用冻结二进制 f1bc72585464 和空历史。

## 验证

[无默认特性 34 项](no-default.txt)，[全部目标检查](check.txt)，[宿主相关 30 项](portable.txt)，[原生 30 项](native.txt)。常规筛选中 5 个依赖实物的诊断默认忽略，打包入口已单独执行。Node [初测](node.txt)因台账不接受“基线”作为决定而失败，改为“诊断”后[复测 13 项全部通过](node-retest.txt)。[加长复核脚本](check-long.cjs)只核验 JSON 结构，均值解释与日程由逐条阅读确认。

```powershell
node "$d/check-long.cjs" > "$d/check-long.txt"
$man='aios-inference/Cargo.toml'
$env:RUSTFLAGS=$null
cargo test --manifest-path $man --offline --no-default-features *> "$d/no-default.txt";Get-Content "$d/no-default.txt"|Select-String 'test result:|error'
cargo check --manifest-path $man --all-targets --offline --features host *> "$d/check.txt";Get-Content "$d/check.txt" -Tail 6
cargo test --manifest-path $man --offline --features host --lib -- host::scheduler host::q8 host::qwen4 host::guide host::generic host::adaptive host::reuse --test-threads=1 *> "$d/portable.txt"; Get-Content "$d/portable.txt" -Tail 6
node --test tools/experiments.test.cjs tools/qwen4-summary.test.cjs *> "$d/node.txt";Get-Content "$d/node.txt" -Tail 10
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --manifest-path $man --offline --release --features host --lib -- host::scheduler host::q8 host::qwen4 host::guide host::generic host::adaptive host::reuse --test-threads=1 *> "$d/native.txt";Get-Content "$d/native.txt" -Tail 6
git -c core.safecrlf=false diff --check;rustfmt +stable-x86_64-pc-windows-gnu --edition 2024 --check aios-inference/src/host/qwen4/mod.rs
node tools/experiments.cjs --check
node --test tools/experiments.test.cjs tools/qwen4-summary.test.cjs *> "$d/node-retest.txt"
```
