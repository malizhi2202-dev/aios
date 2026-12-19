# 0038 纯 CPU 跨请求权重共享消融

Windows 8945HX 32 GB，dev 354721f 工作区。接续 [0037](../0037-cpu-waves/README.md) 和 [0022 FFN](../../../../../tools/cpu-ffn/README.md)。上轮两组均共享矩阵，有独立确认效果的必要。关闭公共前缀，逐请求完整处理模板和正文，禁用 MTP。保持同一进程模型、注意力投影、专家缓存、批次推进、8 线程、88 槽、FP32 KV、行布局与全 Q8 权重相同。仅切换 FFN 和输出词表的跨请求矩阵读取与解包复用。off 逐请求计算这两处，ffn 仅复用前馈矩阵，all 再复用输出词表。用新的 32 题分组测 2/4/8 路，每个宽度内全部模式同题同序，并逐位置比较 token 和停止原因。不同宽度不直接比性能。

## 复现与边界

[源码、模型和二进制摘要](frozen.txt)，[构建](build.txt)，[新题](../../0038-f2a97ea61bc75b58.tsv)，[脚本与新题摘要](input.txt)，[运行脚本](run.ps1)，[审计程序](analyze.cjs)。程序冻结 84b4f5d9287e 后用 v3 生成器出题。保留全题集、顺序和 16–64 token 上限，宽度 2 用 [0–7](w2.tsv)，4 用 [8–15](w4.tsv)，8 用 [16–31](w8.tsv)。每个宽度同一批次输入逐项对照，三个宽度轮换模式顺序，各起独立进程。首批冷，其余批次只保留权重缓存及线程池，用户状态相互独立。无跨题 KV、聊天头快照或用户文本复用。三组前缀长度都必须是 0。输入模板的 16 个 token 在每条请求都重新前向。不同请求即便选择同一专家，仍需独立完成点积，不交换隐藏状态和答案。

```powershell
$q='aios-inference/src/host/qwen4'
$d='docs/benchmark/inference-sets/records/0038-cpu-weight-share'
$b='output/cpu-0038'
New-Item -ItemType Directory $b
$env:RUSTFLAGS='-C target-cpu=native'
rustfmt +stable-x86_64-pc-windows-gnu --edition 2024 "$q/mod.rs"
cargo build --manifest-path aios-inference/Cargo.toml --offline --features host --release --example qwen4 *> "$d/build.txt"
Get-Content "$d/build.txt" -Tail 12
if($LASTEXITCODE){exit 1}
Copy-Item aios-inference/target/release/examples/qwen4.exe "$b/qwen4.exe"
Get-FileHash "$b/qwen4.exe","$q/*.rs","$q/channel/guided/residual.rs","tools/qwen4-cpu.cjs","tools/New-InferenceSet.cjs","output/qwen4-q8-v1/hashes.tsv" |Format-List > "$d/frozen.txt"
Get-Content "$d/frozen.txt" -First 4
$set=node tools/New-InferenceSet.cjs
if($LASTEXITCODE){exit 2}
$set > "$d/set.txt"
Get-Content -Encoding utf8 $set -First 3
Get-FileHash "$d/run.ps1",(Get-Content "$d/set.txt") | Format-List > "$d/input.txt"
& "$d/run.ps1"
node "$d/analyze.cjs" > "$d/comparison.json"
```

- off 在每层分别为各请求执行共享专家和路由专家 FFN、输出词表投影。同一模型仍常驻进程，注意力、混合器和路由器仍用同一批处理入口。这是矩阵复用对照，不是复制多份模型进程。
- ffn 对每层共享专家用多向量 Gate、Up、Down 运算。若多个请求经路由选中相同层的相同专家，首次计算时收集参与请求并批量执行，结果按各自的路由位置分发。AVX-512 Q8 内核将同一块权重展开一次，分别累加不同请求的点积。每个请求仍按原有路由次序归约。
- all 另批量投影 248320 行输出矩阵，每路独立取最大值。复用计数按多服务的输入位置计算，FFN 一次位置对应三个矩阵，不等于实际 SSD 读取次数或物理内存带宽。
- 上述功能均由主引擎 waves 的 AIOS_CPU_WEIGHT_SHARE 控制，默认 all。对照使用 AIOS_CPU_HEADER=0，AIOS_CPU_WAVE 为 2、4、8，AIOS_Q4_THREADS=8，无残差与 MTP。日志中 dense_reuse 与 head_reuse 核对每一轮活跃路数减一的合计，前者再乘 40 层。decode_shared 为实际路由合并的专家位置数。速度扣除每个请求首 token，合计解码输出除以各批从首字到最后一路结束的总时间。短请求结束后会收窄批次。峰值内存为 Windows 工作集。

| 宽度 | 分路 | FFN 共享 | FFN 和词表共享 |
| ---: | --- | --- | --- |
| 2 | [原始](off-2.txt) | [原始](ffn-2.txt) | [原始](all-2.txt) |
| 4 | [原始](off-4.txt) | [原始](ffn-4.txt) | [原始](all-4.txt) |
| 8 | [原始](off-8.txt) | [原始](ffn-8.txt) | [原始](all-8.txt) |


## 新题结果

[完整数据](comparison.json)逐批记录输入、输出与时间。首测总计 32 条回答，每档输出 1235 个 token，去首字后解码 1203 个。宽度内三个配置的输出长度、逐 token ID、停止原因全部一致，未见因切换权重共享产生质量差异。此结论只覆盖同题等价，不评价内容正确率。工作集差异很小，三组都只有一份常驻模型和相同的专家缓存容量。

| 宽度 | 模式 | 总解码 t/s | 比分路 | 含输入 t/s | 峰值 GiB | 首字中位秒 | 专家阶段 ms/输出 | 其中等待读取 | 词表阶段 ms/输出 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | off | 9.465 | — | 4.721 | 13.427 | 7.30 | 42.97 | 10.09 | 12.18 |
| 2 | ffn | 9.565 | +1.06% | 4.991 | 13.426 | 6.80 | 42.98 | 10.03 | 12.05 |
| 2 | all | 9.568 | +1.09% | 4.915 | 13.426 | 7.16 | 45.32 | 11.31 | 9.01 |
| 4 | off | 10.622 | — | 6.263 | 13.559 | 9.63 | 48.18 | 11.74 | 12.14 |
| 4 | ffn | 10.899 | +2.61% | 6.525 | 13.559 | 9.51 | 44.61 | 12.13 | 11.99 |
| 4 | all | 11.853 | +11.59% | 6.980 | 13.559 | 8.47 | 46.04 | 13.13 | 5.17 |
| 8 | off | 11.214 | — | 6.529 | 13.823 | 17.32 | 54.40 | 18.51 | 11.83 |
| 8 | ffn | 10.500 | −6.36% | 6.844 | 13.825 | 16.32 | 59.88 | 28.32 | 11.91 |
| 8 | all | 12.326 | +9.91% | 7.518 | 13.823 | 16.10 | 51.81 | 19.63 | 3.21 |

首轮每个宽度的缓存未命中总数在三档间完全相同，分别为 20636、19904、43299 次，包含输入。解码期两种 FFN 共享模式合并的路由专家位置分别为 3141、10930、41844，常驻共享专家合并 3040、7440、19400 个额外输入。all 再合并输出词表 76、186、485 个额外输入。头部计时包括混合和词表投影，未测硬件性能计数器。跨输入合并没有省掉各路自己的点积。两路中增加词表共享后头部阶段从 12.05 降到 9.01 毫秒，整机只快 0.02%，其他环节会抵消节省的时间。

## 八路反序

首轮 ffn 单独启用时，第一批每个输出的读取等待为 41.13 毫秒，off 同批 22.01 毫秒，第二批分别为 16.04 和 15.16 毫秒。为检查波动，保持程序、输入及题序不变，从 all、off、ffn 改为 ffn、off、all 重跑。[复测脚本](reverse.ps1)，[输入摘要](reverse-inputs.txt)，[ffn](reverse-ffn-8.txt)、[off](reverse-off-8.txt)、[all](reverse-all-8.txt)，[复测审计](reverse.json)。不单独挑选有利轮次。

```powershell
& "$d/reverse.ps1"
```

[两轮汇总](pooled.json)由 [复核脚本](pool.cjs)核对两轮的输入、停止原因和 token，按各档合计 1222 个解码位置除以两轮解码时间求速度。两轮所有档位均逐 token 一致。反序 ffn 第一批主读取等待降到 23.20 ms/输出，但这一档总速仍比反序 off 慢 1.17%。

| 同一组八路 16 题 | 首轮 t/s | 反序 t/s | 合并 t/s | 对 off | 峰值 GiB | 词表阶段 ms/输出 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 分路 | 11.214 | 11.579 | 11.394 | — | 13.823 | 11.66 |
| 仅 FFN | 10.500 | 11.444 | 10.952 | −3.88% | 13.825 | 11.83 |
| FFN 和词表 | 12.326 | 13.046 | 12.676 | +11.25% | 13.824 | 3.18 |

结论为保留 waves 默认 all。两轮都支持合用比两处均分路更快，本次八路 FFN 单独未显示收益。头部时间缩短是主要可定位的改善，未独立测试只共享词表。阶段计时受调度和磁盘等待影响，不把总变化归给某个指令。未测并发服务连续补位、GPU、来宾或更大宽度。0037 全 Q8 与混合的比较是另一套题且复用了模板，不能和这里的数字直接相减。

## 代码检查

[无默认特性 34 通过](no-default.txt)，[所有目标编译检查](check.txt)，[主机 32 通过](portable.txt)，[原生 32 通过](native.txt)，[Node 13 通过](node.txt)。两次筛选各有 6 个依赖本地实物的诊断默认忽略。完整权重测试以本页各次真实生成记录为准。

```powershell
node "$d/pool.cjs" > "$d/pooled.json"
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
