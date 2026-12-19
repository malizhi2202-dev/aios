# 0039 CPU 联合调度

dev 354721f，Windows 8945HX、32 GB，纯 CPU 单模型 8 线程、88 槽/层、FP32 KV、行布局，单路与 2/4/8 路。承接 [0037](../0037-cpu-waves/README.md) 的 10 层原始 Q8、20 层按需补偿、10 层固定混合及 [0038](../0038-cpu-weight-share/README.md) 的 FFN 和词表共享。之前没有同时验证跨路和 MTP。比较同一精度下原 waves 与新组合，不共享提示词前缀。按有效输出测 12 t/s 单路及并发相对两倍目标，记录工作集、逐题 token、停止和回答。验证前不改变默认路径。

## 接入范围与复现

- [主引擎开关](../../../../../aios-inference/src/host/qwen4/mod.rs) 只用于 Windows host 的 waves，AIOS_CPU_JOINT=1 要求 AIOS_CPU_WEIGHT_SHARE=all、无前缀，并指定 MTP 缓存。默认行为不变。测试使用同一程序，从新进程启动每一档，无额外预热，第一批冷启动，后续只复用权重和工作线程，每条请求独立处理完整模板。
- [调度](../../../../../aios-inference/src/host/qwen4/model/schedule.rs) 收集本层所有位置的真实 top-8 路由，先锁定全部缓存命中，再按专家分配任务。命中计算与缺失专家的分批读取重叠。按每路原路由顺序求和，最多 12 组基础矩阵读取并行。联合路径不再使用原第一位置的注意力前猜读，结果包含这项变化。
- [分块和异步读取](../../../../../aios-inference/src/host/qwen4/channel/guided/residual/tiles.rs) 每个专家以最多 8 个位置为一组，Gate 和 Up 配对 64 通道，Down 每块 256 行。先算每个输入的导引投影，高风险时向 4 个后台读取线程提交补偿。就绪按专家开始计算时已完成计。还没准备好时同一个 OnceLock 同步保证数据可用。分块计数是逻辑复用量，不能直接换算成 SSD 或内存读取节省。
- [逐路 MTP](../../../../../aios-inference/src/host/qwen4/waves/joint.rs) 使用短词表，候选分差至少 1.5，每路每轮最多一个额外候选。1–8 路最多合计 16 位置。主模型仍按全词表贪心验证，拒绝仅回滚该路 KV、卷积、递归及 PLE 状态，接受后更新该路 MTP。预填充也更新各自 MTP。未做多级预测链。日志 times 的联合模式依次记录轮耗时毫秒、活跃请求数、候选数和采纳数。
- [冻结摘要](frozen.txt)、[输入摘要](input.txt)、[构建日志](build.txt)、[新题](../../0039-1b842bf39e7fb300.tsv)、[运行脚本](run.ps1)、[固定题脚本](qa.ps1)、[审计](analyze.cjs)、[复核](review.cjs)。先冻结程序 5f7e49430cb0，生成器 v3 随机种子 1b842bf39e7fb300。新题按原顺序分给 1/2/4/8 路，每档分别 0–7、8–15、16–23、24–31。每档同题对照，不能将档位间差异全部归因于并发。16–64 token 上限，短请求结束不补位。每组先跑一次，复测时交换组内顺序。固定题沿用 0037，分开评价历史回归。
- 解码 t/s 为各批实际输出减每路首 token 后求和，除以各批末次输出与首字时间差之和。计入真实 EOS，预测失败不计作输出。含输入速度为输出总数除以各批墙钟时间和。首字包含完成全批提示的等待，排除加载。峰值为 Windows 进程工作集，包含缓存、各路独立状态、MTP 和缓冲区。8 计算线程外另有 I/O 线程。测量的是离线批次，未测在线补位、取消、GPU、VMware、CPU 频率或物理带宽。

在仓库根目录使用空的证据目录复现，保留既有日志。首次生成新题使用下列命令，复测则直接将 set.txt 指向本轮题集，避免重抽。

```powershell
$q='aios-inference/src/host/qwen4'
$d='docs/benchmark/inference-sets/records/0039-cpu-joint'
$b='output/cpu-0039'
New-Item -ItemType Directory $b
$env:RUSTFLAGS='-C target-cpu=native'
rustfmt +stable-x86_64-pc-windows-gnu --edition 2024 "$q/mod.rs"
cargo build --manifest-path aios-inference/Cargo.toml --offline --features host --release --example qwen4 *> "$d/build.txt"
Get-Content "$d/build.txt" -Tail 12
if($LASTEXITCODE){exit 1}
Copy-Item aios-inference/target/release/examples/qwen4.exe "$b/qwen4.exe"
Get-FileHash "$b/qwen4.exe","$q/*.rs","$q/channel/guided/residual.rs","$q/channel/guided/residual/tiles.rs","$q/model/schedule.rs","$q/waves/joint.rs","output/cpu-0037/residual/hashes.tsv","output/qwen4-mtp-q8-v1/hashes.tsv","tools/qwen4-cpu.cjs","tools/New-InferenceSet.cjs","output/qwen4-q8-v1/hashes.tsv" |Format-List > "$d/frozen.txt"
Get-Content "$d/frozen.txt" -First 4
$set=node tools/New-InferenceSet.cjs
if($LASTEXITCODE){exit 2}
$set > "$d/set.txt"
Get-Content -Encoding utf8 $set -First 3
Get-FileHash "$d/run.ps1",$set|Format-List > "$d/input.txt"
& "$d/run.ps1"
node "$d/analyze.cjs" > "$d/comparison.json"
& "$d/qa.ps1"
node "$d/review.cjs" qa > "$d/quality.json"
& "$d/run.ps1" -Cases joint-1,base-1,base-2,joint-2,joint-4,base-4,base-8,joint-8 -Repeat
node "$d/review.cjs" > "$d/paired.json"
```


## 首测

[自动核验与逐题输出](comparison.json)。每行先基线再联合。两组均为 0037 的同一混合方案，均开启 0038 的跨请求共享。8 路随后补跑长请求以确认批次收窄的影响。

| 宽度 | 控制与联合原始记录 | 解码总 t/s | 全部活跃 t/s | 每请求解码速率均值 | 含输入总 t/s | 首字中位秒 | 工作集峰值 GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | [基线](base-1.txt) [联合](joint-1.txt) | 8.33 → 10.26 | 8.33 → 10.26 | 8.33 → 10.25 | 3.93 → 4.23 | 4.48 → 4.50 | 12.76 → 13.06 |
| 2 | [基线](base-2.txt) [联合](joint-2.txt) | 10.01 → 11.81 | 11.21 → 12.66 | 6.37 → 7.43 | 5.50 → 6.09 | 6.24 → 6.37 | 13.10 → 13.25 |
| 4 | [基线](base-4.txt) [联合](joint-4.txt) | 10.65 → 14.03 | 11.85 → 15.69 | 3.59 → 4.66 | 6.33 → 7.97 | 9.73 → 8.73 | 13.23 → 13.54 |
| 8 | [基线](base-8.txt) [联合](joint-8.txt) | 14.67 → 16.38 | 15.33 → 15.14 | 2.74 → 2.90 | 8.09 → 9.01 | 15.59 → 14.02 | 13.21 → 13.90 |

| 宽度 | MTP 算分 / 提交 / 采纳 | 补偿开始计算时已就绪 / 提交 | 复用分块 / 实际处理分块 | 触及上限 |
| --- | --- | --- | --- | --- |
| 1 | 170 / 108 / 91 | 6026 / 9224 | 418672 / 4742288 | 7/8 |
| 2 | 195 / 147 / 111 | 5794 / 9798 | 1402176 / 4197824 | 7/8 |
| 4 | 185 / 142 / 121 | 4830 / 9493 | 1976576 / 3533824 | 8/8 |
| 8 | 168 / 110 / 92 | 3443 / 6230 | 2444240 / 2645040 | 6/8 |

首测两组均输出 1184 个 token，扣首字 1152 个。32 题逐 token、停止原因、文本均相同。ID 6 尚未输出均值就截断，ID 14 未完整给出两条建议。28 题到长度上限，不能从这些短片段推出完整问答正确率。分块复用包括模板独立前向、正文和推测位置，单路的分块复用来自 MTP。共享的总量包含原来已有的能力，不能单独归因到这次修改。每请求解码速率先按各路有效输出除以其自身首字到完成的时长，再求算术平均。


## 质量回归

[原题与标准答案](../0037-cpu-waves/set.cjs)、[全 Q8](qa-q8-8.txt)、[混合基线](qa-base-8.txt)、[四项联合](qa-joint-8.txt)、[逐题审计](quality.json)。同程序八路，前缀为零，24 道封闭题上限 12，8 道开放题上限 40。这是固定集复测。与新题分开计分。

- 基线和联合在 32 个请求的输入、输出、长度及停止原因上全同。连同新题共 64 个不同请求，没有观察到新增的变化。
- 封闭题按原标准移除末尾 EOS 和首尾空白，严格匹配 Q8 为 19/24，混合两组均 21/24。Q8 失败 ID 1、20、23、24、29，混合失败 20、23、29。忽略多余空格、标点、加粗、首字母大小写后，三组内容均 23/24。ID 23 中位数应为 6，Q8 答 18，混合答 8。格式改善不计作推理改善。
- 全 Q8 与联合的不同输出为 ID 1、8、9、10、11、13、23、24、29。开放题 ID 10 要求一句提醒，Q8 给出一句，混合两组给多个版本且截断。ID 8 两种精度均截断，Q8 已提到凝结，混合尚未写到。ID 9 两者都提到长尾夹且未完成。ID 11、13 措辞有变化而核心意思一致，ID 12、14、15 相同，ID 12 “旧物新知”没有明确表达交换。旧有的精度差异仍在。短题和单次贪心相同不能代表长上下文、其他采样或其他模型。


## 倒序复测与合并

[同题两轮统计](paired.json)。倒序只调换先跑的程序，请求顺序相同。合并速率用两轮有效输出总数除以总解码时间。工作集取两轮的较大值。复测基线、联合与首测基线的 32 题逐 token 仍无差异。

| 宽度 | 倒序基线 → 联合 t/s | 合并基线 → 联合 t/s | 增幅 | 合并每路均值 t/s | 合并含输入 t/s | 峰值 GiB |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | [8.80](repeat-base-1.txt) → [10.19](repeat-joint-1.txt) | 8.56 → 10.22 | +19.4% | 8.58 → 10.33 | 4.06 → 4.35 | 12.77 → 13.06 |
| 2 | [9.96](repeat-base-2.txt) → [12.26](repeat-joint-2.txt) | 9.98 → 12.03 | +20.6% | 6.34 → 7.55 | 5.47 → 6.26 | 13.10 → 13.25 |
| 4 | [9.74](repeat-base-4.txt) → [13.93](repeat-joint-4.txt) | 10.17 → 13.98 | +37.5% | 3.41 → 4.67 | 6.28 → 7.95 | 13.24 → 13.54 |
| 8 | [14.36](repeat-base-8.txt) → [17.20](repeat-joint-8.txt) | 14.51 → 16.78 | +15.7% | 2.66 → 2.99 | 8.04 → 9.22 | 13.22 → 13.90 |

两轮中各档均有提速。单路离 12 还差 1.78 t/s。并发相对同档基线均未翻倍。8 路合计仅有 12 个基线、8 个联合满载解码轮，分别为 14.66 和 15.87 t/s，另用长输出集核查。计时区间和候选数量会改变满载轮数，不能以轮数推算输出量。


## 八路等长对照

运行 `& "$d/full.ps1"`，使用 [0037 八个长回答](../0037-cpu-waves/full.tsv)。[基线](full-base-8.txt)、[联合](full-joint-8.txt)、[逐题比较](full.json)。单轮先基线后联合。各输出 512 token，其中解码 504 个，全同。虽然每路都生成 64 个，MTP 各路采纳次数不同，先完成的请求会退出。整批解码 39.41 → 34.79 秒，总吞吐 12.79 → 14.49 t/s（+13.3%）。只取全部 8 路仍在生成的轮次，基线 63 轮为 12.79，联合 41 轮为 14.56 t/s。首字 18.72 → 14.75 秒，最后一路完成 58.13 → 49.54 秒，工作集 13.44 → 14.12 GiB。联合接受 159/214 个提案，补偿开始计算时已就绪 5488/11815。进程累计 CPU 秒从 241.28 增至 271.27，墙钟缩短没有带来 CPU 总工作量下降。

## 结论与验证

四项作为一组显式接入主引擎，沿用原有的默认配置。四项之间没有单独消融，不能根据整体提速判定每项都有效。高并发长请求里约一半补偿未能在专家开始计算前就绪，未测实际阻塞占比。后续可分别统计就绪前的阻塞时间和 MTP 算分开销，按满载程度比较不同的预测阈值。未达到单路 12 或并发翻倍，也未解决原混合精度的回答差异。

构建日志的 evaluate 死代码警告来自转换测试包装函数。冻结测试程序后仅给该包装函数补了 cfg(test)，性能和问答均使用冻结程序。[收尾文件摘要](final-files.txt)。[无默认特性](no-default.txt)、[全部宿主目标](all-targets.txt)、[宿主相关测试](portable.txt)、[原生相关测试](native.txt)、[Node](node.txt)。

```powershell
$man='aios-inference/Cargo.toml'
$env:RUSTFLAGS=$null
cargo test --manifest-path $man --offline --no-default-features *> "$d/no-default.txt";Get-Content "$d/no-default.txt"|Select-String 'test result:|error'
cargo test --manifest-path $man --all-targets --offline --features host -- --test-threads=1 *> "$d/all-targets.txt"; Get-Content "$d/all-targets.txt" | Select-String "failed;|^error" |Select-Object -First 5
cargo test --manifest-path $man --offline --features host --lib -- host::scheduler host::q8 host::qwen4 host::guide host::generic host::adaptive host::reuse --test-threads=1 *> "$d/portable.txt"; Get-Content "$d/portable.txt" -Tail 6
node --test tools/experiments.test.cjs tools/qwen4-summary.test.cjs *> "$d/node.txt";Get-Content "$d/node.txt" -Tail 10
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --manifest-path $man --offline --release --features host --lib -- host::scheduler host::q8 host::qwen4 host::guide host::generic host::adaptive host::reuse --test-threads=1 *> "$d/native.txt";Get-Content "$d/native.txt" -Tail 6
git -c core.safecrlf=false diff --check;rustfmt +stable-x86_64-pc-windows-gnu --edition 2024 --check aios-inference/src/host/qwen4/mod.rs
node tools/experiments.cjs --check
```


无默认特性 34 通过。宿主全部目标 90 个库测试和 5 个示例测试通过，30 个按既有标记忽略。相关子集普通和 native 各 34 通过、6 忽略，Node 13 通过。无新增测试失败。实际模型用冻结程序执行，收尾改动不改变推理计算。
