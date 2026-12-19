# 0037 Qwen4 35B 纯 CPU 共享批处理与按需补偿

dev 354721f 工作区，Windows 8945HX 32GB。承接 [0036](../0036-cpu-guided/README.md)。上次只有单路，切换组常读双份且批处理逐行调用。本轮实现同进程独立状态、批量前向和共享专家核，对照 Q8 与逐层分配精度并按需读补偿的组合。单路、2、4、8 路均以真实输出计，比较总速度、各路速度、内存、停止原因及质量。8 线程，88 槽，FP32 KV，贪心，行布局。并发入口统一关闭 MTP 和候选 token 推测，避免将验证宽度计为用户请求数。无 GPU、无来宾。

## 预处理

使用 0036 原有校准和权重，另写目录，不覆盖旧数据。每层以 0033 的 32 个实际路由样本评价专家输出相对 Q8 的误差。预定 10 层恢复完整 Q8、10 层只用基础权重、20 层动态补偿。只在选中的 64 个通道计算残差，保留全部通道。

```powershell
$q='aios-inference/src/host/qwen4'
$d='docs/benchmark/inference-sets/records/0037-cpu-waves'
$b='output/cpu-0037'
New-Item -ItemType Directory $b
$env:AIOS_CHANNEL_CAL=(Resolve-Path 'docs/benchmark/inference-sets/records/0033-cpu-switch/control.txt').Path
$env:AIOS_RESIDUAL_SOURCE=(Resolve-Path 'output/cpu-0036/mixed').Path
$env:AIOS_RESIDUAL_DEST="$((Resolve-Path $b).Path)/residual"
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --manifest-path aios-inference/Cargo.toml --offline --release --features host --lib residual::convert -- --ignored --nocapture --test-threads=1 *> "$d/pack.txt"
Get-Content "$d/pack.txt" -Tail 6
```

转换在 [pack.txt](pack.txt) 完成，85.86 秒。每层 32 个样本，各取一个真实路由专家。以专家输出差平方和除以 Q8 输出平方和，开方后在 40 层间按未补偿误差降序排序。层号从零开始。层 6、7、8、9、10、16、30、33、37、38 恢复原 Q8，其中 38 层相对误差最高 7.22%。0、1、2、4、22、24、25、26、29、36 层只用 320 Q8 与 192 Q4，不计算导引。其余 20 层动态补偿。只用校准集，分层指标没有考虑最终 logits、路由概率或跨层误差累积。

[残差缓存清单](residual-hashes.tsv)覆盖原型转换器为 40 层保留的文件，合计 30498049652 字节。正式运行只为动态层打开差值文件。每个混合专家基础矩阵 2752512 字节，另有 221184 字节的可选差值。切换组原 Q8 仅用于离线转换。对解码后的 Q8 与 Q4 权重做差，再量化为 Q4。计算时按需对 Gate、Up 两项先加补偿再激活，用同一激活对 Down 求基础项和补偿项，近似恢复原精度。专家驻留期间第一个高精度请求触发一次读取，其他请求共享缓存。淘汰后可重读。新旧实验文件均保留，未测全盘删除旧转换中间件后的空间节省。

## 冻结与工作负载

```powershell
$env:RUSTFLAGS='-C target-cpu=native'
rustfmt +stable-x86_64-pc-windows-gnu --edition 2024 "$q/mod.rs"
cargo build --manifest-path aios-inference/Cargo.toml --offline --features host --release --example qwen4 *> "$d/build.txt"
Get-Content "$d/build.txt" -Tail 12
if($LASTEXITCODE){exit 1}
Copy-Item aios-inference/target/release/examples/qwen4.exe "$b/qwen4.exe"
Get-FileHash "$b/qwen4.exe","$q/*.rs","$q/channel/guided.rs","$q/channel/guided/residual.rs","tools/qwen4-cpu.cjs","output/qwen4-q8-v1/hashes.tsv","output/cpu-0036/mixed/hashes.tsv","$b/residual/hashes.tsv" |Format-List > "$d/frozen.txt"
Copy-Item "$b/residual/hashes.tsv" "$d/residual-hashes.tsv"
Get-Content "$d/frozen.txt" -First 4
node "$d/set.cjs"
Get-FileHash "$d/set.cjs","docs/benchmark/inference-sets/0037-wave37.tsv","$d/run.ps1" | Format-List > "$d/inputs.txt"
& "$d/run.ps1"
```

[构建](build.txt)、[模型清单与程序 SHA256](frozen.txt)、[出题脚本和期望](set.cjs)、[完整新题](../../0037-wave37.tsv)、[输入散列](inputs.txt)、[运行参数](run.ps1)。冻结程序 0fceecb5892a 后手工编写，固定顺序，无随机抽题。24 道封闭题 12 token、8 道开放题 40 token。每组跑全部 32 题。严格分只剥离结尾 EOS 标记和首尾空白，另复核内容。ID 8–15 集中排列，用于在 8 路下观察较长的同时生成。程序按当前路数从题集顺序分组，TSV 的 batch 是按最大宽度预排的组号。不同请求使用独立会话。每个宽度、精度均新进程，模型加载不计入首字时间，无额外预热。首批计入公共聊天头的计算，后续复用这 16 个固定 token 的状态，不复用用户输入。

首次运行的 PowerShell 脚本通过 SetEnvironmentVariable 设置空值仍保留了旧开关的名称，进程在首题前拒绝不兼容参数，[报错](startup-failed.txt)保留。仅改为清除当前进程变量，[修正后脚本摘要](run-fixed.txt)。同一二进制与题集全部重跑。各宽度交替改变精度组顺序，未复测重复轮。

所有请求在批次启动时已提交。每路独立持有注意力、递归和卷积状态，共用线程池和专家缓存。先批量处理长短不同的输入，再同步产生首 token，较短输入会等待。每个解码步把仍活跃的请求交给同一次前向，结束的请求不再计算，无新请求插队。按路由聚合相同专家，Q8 和 Q4 的权重解包跨位置复用，差值只对需要的行分组计算。每个动态层每输入只计算一份投影，供 8 个专家作判定。

解码总速为每题去首 token 后合计数量除以各批首 token 至最后一路结束的时间之和。每配置槽速度为总速除以配置宽度。活跃路速度按各路实际解码时间加权，另计全员活跃轮吞吐和含输入的端到端速度。首字为引擎完成首 token 的时间，批次日志是结束后写出，未测网络或客户端流式呈现。峰值为 Windows 进程峰值工作集，非系统总占用。单进程单模型，未测多个独立进程的资源开销。


## 结果核对方法

[逐批检查](audit.cjs)从进程日志核对题号、真实输入 token、每批同时活跃请求、每步时间、停止原因、投影计数、补偿读取以及内存。导引方案须满足实际计算输入位置数乘 20 等于投影次数，投影次数乘 8 等于专家判断次数。记录含输入和输出，解码期专家复用另列。[跨宽度对照](compare.cjs)按相同精度的单路核对每道题的 token、停止原因和不同精度的回答。

第一轮单路 ID 8 有明显长尾，全 Q8 去首 token 4.751 秒，混合 11.375 秒。两组同为 39 个解码步，该题全程主读取等待 1.086 与 3.787 秒，未拆分补偿读取时间与系统调度，原因未定。首轮数据不剔除异常。另注册 [复测脚本](old.ps1)，在主测试之后交换精度顺序重新跑一遍单路全套，题序和参数不变。还以 8 路先复测 [0036 原例](old.tsv)，取核查题 7、8、11、14、3 和开放题 3、8、19，重编号 0–7。旧题不计入新题成绩。初次运行脚本的散列见 [修正](run-fixed.txt)，新增旧题开关的 [中间版](scripts.txt) 和 [逆序复测开关](scripts-retest.txt) 不影响已运行的主测试进程。

```powershell
& "$d/old.ps1"
foreach($case in 'q8-1','mix-1','mix-2','q8-2','q8-4','mix-4','mix-8','q8-8','old-mix-8','old-q8-8','repeat-mix-1','repeat-q8-1'){
    node "$d/audit.cjs" $case > "$d/$case.json"
    if($LASTEXITCODE){throw $case}
}
node "$d/compare.cjs" > "$d/comparison.json"
```

| 模式 | 单路 | 2 路 | 4 路 | 8 路 | 逆序单路 | 8 路旧题 |
| --- | --- | --- | --- | --- | --- | --- |
| 全 Q8 | [原始](q8-1.txt) | [原始](q8-2.txt) | [原始](q8-4.txt) | [原始](q8-8.txt) | [原始](repeat-q8-1.txt) | [原始](old-q8-8.txt) |
| 按层混合 | [原始](mix-1.txt) | [原始](mix-2.txt) | [原始](mix-4.txt) | [原始](mix-8.txt) | [原始](repeat-mix-1.txt) | [原始](old-mix-8.txt) |


## 首轮单路与并发

| 路数 | 方案 | 总解码 t/s | 每槽 t/s | 每活跃路 t/s | 实际平均活跃数 | 含输入 t/s | 首字中位秒 | 间隔 P95 毫秒 | 峰值 GiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Q8 | 8.57 | 8.57 | 8.57 | 1 | 2.21 | 2.72 | 143 | 13.42 |
| 1 | 混合 | 6.93 | 6.93 | 6.93 | 1 | 2.34 | 2.60 | 326 | 12.81 |
| 2 | Q8 | 10.74 | 5.37 | 6.41 | 1.68 | 2.75 | 4.68 | 214 | 13.49 |
| 2 | 混合 | 10.55 | 5.27 | 6.16 | 1.71 | 3.03 | 4.28 | 228 | 13.45 |
| 4 | Q8 | 11.40 | 2.85 | 3.92 | 2.91 | 3.22 | 7.63 | 427 | 13.62 |
| 4 | 混合 | 12.33 | 3.08 | 3.91 | 3.16 | 3.70 | 6.85 | 344 | 13.66 |
| 8 | Q8 | 12.32 | 1.54 | 2.39 | 5.15 | 3.53 | 14.05 | 757 | 13.88 |
| 8 | 混合 | 13.39 | 1.67 | 2.54 | 5.27 | 4.06 | 12.65 | 631 | 13.75 |

各宽度全 Q8 输出 269 token，混合 284。两种权重生成内容不同，尤其 ID 10 的输出时长改变了并发重叠。首轮混合相对 Q8 总解码依次变化 −19.12%、−1.78%、+8.20%、+8.67%。每活跃路速度反映完成较快的请求提前退出后的状态。首轮 8 路两组分别只有 6 个解码步全员同时活跃，不能把全程总速解释为 8 个同长任务的持续满载表现。

混合精度每组 19860 次共享导引投影、158880 次判断，121833 次选择补偿。随并发增加实际读取补偿文件分别 16323、16813、17600、18141 次。包含输入的混合专家跨路复用位置分别 0、19438、45222、75867。解码期全部路由专家复用位置依次为 0、3905、9119、16447，占 0%、4.84%、11.31%、20.40%。全 Q8 也使用相同的跨路批处理，复用率为 0%、5.06%、10.94%、20.95%。比较反映整个组合，未单独消融每个组件。页读取和工作集不能换算为物理内存带宽。全 Q8 单路基线与 0036 的题目和 MTP 开关不同。

## 回答核查

[对照结果](comparison.json)列出逐题原文、所有宽度差异和旧题。2、4、8 路分别与相同精度单路比较，每题 token 序列和停止原因全同。故质量按每套权重各 32 题核算。没有额外观察到并发状态污染，单轮样本不保证任意上下文均等价。

- 24 道封闭题严格全 Q8 19、混合 21。ID 1 英文逗号后空格与 ID 24 加粗在混合组消失。两组 ID 20 多句号，ID 29 分别多加粗或首字母大写。事后忽略附加格式，只核可见结论，两组均 23/24。ID 23 中位数应为 6，Q8 给出 18，混合给出 8。
- 8 道开放题按出题时的要点复核。ID 8 两组均提到降温和露点，均截断，混合未完整写出凝结。ID 9 两组都选择长尾夹并开始介绍绕线，均截断。ID 10 全 Q8 满足时间、任务与一句话要求，混合给多个版本并截断。ID 11、13、14、15 两组均满足要求。ID 12 均答“旧物新知”，未明确体现交换。开放题有边界判断，不将字面差异等同于错误。


## 上轮旧题

8 路旧题另计。以下按 [old.tsv](old.tsv) 顺序标号，输入、长度和停止证据见[全 Q8](old-q8-8.json)和[混合](old-mix-8.json)。

| ID | 核查目标 | 全 Q8 | 按层混合 |
| --- | --- | --- | --- |
| 0 | CABACBBA 的 B 个数 | 3 | 4，仍错误 |
| 1 | 两集合交集 | 3,7 | 写出 3,4,7 后截断，内容和格式均错误 |
| 2 | 周五十天后 | 周一 | 周一，0036 导引组当时答周三 |
| 3 | 降价再涨价 | 截断没给 96 | 截断没给 96，0036 导引组当时答对 |
| 4 | 六个数的中位数 | 3，应为 5 | 3，应为 5 |
| 5 | 90 分钟阅读和两次休息 | 合计 90 分钟，两次休息 | 排了两次休息，合计 90 分钟后又称剩余 10 分钟 |
| 6 | 打包书籍 | 建议小箱 | 截断，未说完整 |
| 7 | 中文描述中秋 | 中文 | 中文 |

旧题是针对性诊断，不能并到新题分数。0036 的 MTP 与本轮设置不同，只比较已知现象是否再现。对业务优先保证质量时保留全 Q8 更稳妥。


## 8 路持续满载

由于首轮实际同时活跃的 8 路解码步只有 6 轮，在正式对照之外另加 [8 个不同的长输出请求](full.tsv)。[脚本](full.ps1)由 old.ps1 在旧题后、反序单路前调用，见[最终运行脚本摘要](scripts-final.txt)。在同一进程内 8 条独立请求各生成 64 个 token，均达到长度上限。两组均有 63 个完整 8 路解码步，共 504 个去首 token 后的位置。与正式集分列，用于比较持续满载，不评价截断后的答题质量。

```powershell
foreach($case in 'full-q8-8','full-mix-8'){
    node "$d/audit.cjs" $case > "$d/$case.json"
}
```

| 方案 | 总解码 t/s | 每路 t/s | 峰值 GiB | 首字秒 | 全批秒 | 含输入 t/s | 解码期专家复用 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [全 Q8](full-q8-8.txt) | 12.24 | 1.53 | 13.90 | 16.45 | 57.64 | 8.88 | 28.27% |
| [混合](full-mix-8.txt) | 13.76 | 1.72 | 13.50 | 15.24 | 51.86 | 9.87 | 28.77% |

[全 Q8 复核](full-q8-8.json)与[混合复核](full-mix-8.json)显示全员活跃 63 轮，混合总速提高 12.49%，峰值工作集减少 0.40 GiB。程序对不同请求做实际共享矩阵运算，无跨请求状态共享。该补测只跑了一轮，包含进程冷首批，未作频率锁定或温度控制。


## 单路反序对照和结论

单路第二次混合先跑，[混合](repeat-mix-1.json) 8.429 t/s，[Q8](repeat-q8-1.json) 8.925 t/s。ID 8 的混合解码时间从 11.375 回落到 5.039 秒，首轮长尾没有重现。两轮合并按总 token 和总解码时间计算，Q8 8.742、混合 7.605 t/s。复测逐题输出不变。两轮均未观察到混合单路解码加速。无 MTP 不能外推到原来使用推测解码的工作负载。

保留主引擎共享批处理与可选补偿缓存，默认全 Q8。单路未达到 12 t/s，8 路吞吐提高伴随较长首字和明显的单路降速。新题和旧例均说明不能宣称混合质量等价。尚未验证更大批次、长期负载、在线调度与取消、跨模型或来宾。下一步单独测矩阵权重共享带来的变化。普通单路 decode 也可显式选择残差缓存，本轮整模型实测使用 waves 入口。

## 代码验证

构建后仅对 residual.rs 追加条件编译测试，覆盖八行单独与分组 Q4、任意选中数及读取对齐。调度器键包含该文件源码，重建后单路调度历史会隔离。waves 没有读取此调度历史。验证日志包含 [无默认](no-default.txt)、[全部目标检查](check.txt)、[主机](portable.txt)、[原生](native.txt)、[Node](node.txt)。

```powershell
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
```

