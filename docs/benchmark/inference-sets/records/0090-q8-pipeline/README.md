# 0090 · 35B 全 Q8 单路与四路混合推理

d55cf4a 工作区含 0087–89。仅 Windows Lab 自研 DX12。基线为 10 线程、96 CPU 槽、FP32 KV、MTP、同预算热点。逐开关、组合与反向对照分别保存。先做小集硬件校验，候选冻结后另出新题。

## 固定条件和复现

Ryzen 9 8945HX、32 GB、RTX 5070 Laptop 8 GB，DX12 cs_6_4。Qwen4-35B-A3B 主模型与 MTP 使用 Q8 权重，激活沿用 32 个元素一组的 Q15，KV 为 FP32，联合预填充和验证。固定 10 线程、16 个共享前缀 token、CPU 总槽数 3840、显存热点 1360 槽（K34，4590 MiB）。显存另含 545.6 MiB 词表及可选 720 MiB 输入投影。权重校验清单、分词器、路由档案、题集、EXE 和 DLL 的 SHA-256 见每份 txt 首行。默认维持旧路径。

| 模式 | 在 AIOS_LAB_Q8_DX12=head 和 AIOS_LAB_HOT_PROFILE 基础上加的开关 | 用途 |
| --- | --- | --- |
| a | 无 | 词表与每层固定 34 个热点上 GPU |
| h | AIOS_LAB_Q8_CHAIN=1 | GPU gate/up、SiLU、Q15 打包、down。三次派发共一次提交和回读，CPU 仍按路由顺序合并 |
| d | AIOS_LAB_Q8_DENSE=1 | 30 层线性注意力 in_proj_qkv 和 10 层全注意力 q_proj，均为 8192×2048，GPU 完成后 CPU 做其余矩阵 |
| p | d 加 AIOS_LAB_Q8_ASYNC=1 | 同一组矩阵，GPU 提交后 CPU 计算 Z/A/B 或 K/V，最后等待并合并 |
| g | AIOS_LAB_Q8_GLOBAL=1 | 启动按历史路由边际次数分配 GPU 槽，运行中按实际非 GPU 专家分组次数每 64 个前向调整 CPU 槽，历史减半，每层最多增减 4，限 64–128 |
| z | h+d+p+g | 同测四项 |

显存不足时可另设 AIOS_LAB_HOT_K=auto 按剩余预算选档。本轮固定值由 run.cjs 指定。运行时只动 CPU 配额，GPU 不换入换出。验证开关 AIOS_DX_VERIFY=1 会额外复算热点两次分派路径、主干和词表，与 CPU 逐位检查；热点链另逐值统计最终 down 绝对误差，非有限或达到 0.001 即中止。此门槛仅排除明显数值错误，任何 token 或停止原因改变仍单独记录。

从仓库根执行下列命令。原始日志以排他方式新建，复跑要更换标签尾号。set.cjs 只在首次生成时执行，种子 903517，固定 32 条中英文问题，规范化后与历史题库去重；另有单题 256 上限。qwen4-cpu.cjs 按行读取 ID、长度和提示，无法据此验证工作区隔离。

```powershell
$r='docs/benchmark/inference-sets/records/0090-q8-pipeline'
tools/Build-Qwen4Dx.cmd general
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --release --locked --offline --manifest-path aios-inference-lab/Cargo.toml --target-dir output/aios-lab
node $r/run.cjs quickz1 widez1 speeda1 speedh1 speedd1 speedp1 speedg1 speedz1
```

[构建](build1.txt)与[测试](test1.txt)通过，122 个库测试、另外两个测试通过，6 忽略。主程序和测试构建使用 dc99050 的共享代码快照及当前 Lab 覆盖文件。生成速度为总首字后 token 数除以各批最后减首次发射的总时间。P95 是验证步之间的时间，单步可以产出多个 token。含首字从请求开始计算，不含模型初始化。设备占用用 nvidia-smi 每 500 ms 采样，RSS 来自宿主日志。

## K34 等槽实验

[输入](../../0090-q8.tsv) · [逐轮指标和差异](k34.json) · [核验脚本](check.cjs) · [汇总脚本](report.cjs)。正序 a h d p g z，反向 z g p d h a。每轮独立启动，单路共 32 题。按两轮总生成数和总时长合并。首字列为两轮各自中位数的平均，间隔列为两轮各自 P95 的平均，显存为采样最大值。差异按零基 ID 与 a 比，正反同模式逐 token 及停止原因一致。

| 模式 | 正序 t/s | 反向 t/s | 合并 t/s | 相对 a | 含首字 t/s | 首字 ms | 间隔 ms | 显存 MiB | 差异 ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| a | [12.838](speeda1.txt) | [13.962](speeda2.txt) | 13.376 | — | 5.982 | 1125 | 233 | 5198 | — |
| h | [13.043](speedh1.txt) | [13.328](speedh2.txt) | 13.184 | −1.44% | 5.984 | 1144 | 227 | 5218 | 1 |
| d | [14.187](speedd1.txt) | [14.836](speedd2.txt) | 14.504 | +8.44% | 6.397 | 1081 | 233 | 5918 | 无 |
| p | [15.590](speedp1.txt) | [15.787](speedp2.txt) | **15.688** | **+17.29%** | 6.819 | 984 | 207 | 6091 | 无 |
| g | [12.915](speedg1.txt) | [13.105](speedg2.txt) | 13.009 | −2.74% | 5.927 | 1189 | 248 | 5198 | 无 |
| z | [15.595](speedz1.txt) | [15.373](speedz2.txt) | 15.483 | +15.75% | 6.774 | 1054 | 210 | 5918 | 1、30 |

* p 相对 d 另增 8.16%。两轮各 16,600 次稠密提交，主线程等待从 4168/3993 ms 降至 999/889 ms。等待含回读开销，不能等同于纯 GPU 计算时间。d 和 p 的热点等待也明显低于 a，整机时钟及调度可能参与变化。a 第二轮快于第一轮，绝对值存在波动。
* h 每批热点提交从两次减到一次，GPU 内多一次中间拷贝，仍有 CPU 冷专家和路由归并。ID 1 的“正确写法是”变为“正确的成语是”，均给出“按部就班”。z 另改变 ID 30 铜锅导热回答的开头，输出上限 8，不能判完整回答质量。h 和 z 均未通过等价验收。
* g 的 GPU 各层为 24–39 槽，CPU 每轮共移动 263 槽，热点向量从 174778 升到 175216。增加的覆盖没有带来稳定收益。两种分配联动，不能据此归因到其中一种。
* [单路](quickz1.txt)和[设置宽度 8，实际 4 路](widez1.txt)复算同一组 4 题，全部输出相同。原热点两级、主干及词表 CPU 逐位检查通过。单路新热点链与原路径比较 54,857,728 个 down 值，其中 36,723,764 个不同，并发比较 54,120,448 个，其中 36,223,077 个不同。两次最大绝对误差均 4.339218e−5。此处验证开销不计入性能。
* [DFlash2 适配、容量和收支分析](draft.md)。仍为研究，以上成绩全用原 MTP。

```powershell
node $r/run.cjs speedz2 speedg2 speedp2 speedd2 speedh2 speeda2
node $r/report.cjs speeda1 speedh1 speedd1 speedp1 speedg1 speedz1 speedz2 speedg2 speedp2 speedd2 speedh2 speeda2
```

## 贴近显存上限的复核

[构建产物和本轮源码散列](sha256.txt)。a 固定每层 42 个热点（5670 MiB），p 固定每层 39 个（5265 MiB）并加 720 MiB 投影。两者词表相同。p 启动时余量 5517 MiB，预留 128 MiB 后允许 K39，K40 需要 5528 MiB。这里只比较两套配置，拆分开关贡献看上表。

| 负载 | a 两轮 t/s | p 两轮 t/s | 合并 a → p | 变化 | 含首字 a → p | 设备峰值 MiB |
| --- | --- | --- | --- | ---: | --- | --- |
| [单路 32 题](room.json) | [13.415](speeda3.txt) / [14.433](speeda4.txt) | [15.788](speedp3.txt) / [15.749](speedp4.txt) | 13.905 → **15.769** | +13.40% | 6.337 → 6.993 | 6424 → 6749 |
| [单路 256 上限](long.json) | [13.394](longa1.txt) / [13.686](longa2.txt) | [16.033](longp1.txt) / [15.915](longp2.txt) | 13.538 → **15.973** | +17.99% | 10.346 → 11.892 | 6282 → 6705 |

两组 ABBA 的输入、逐 token 和停止原因一致。单路每轮 32 题共 409 个首字后 token，RSS 采样峰值约 15.44 GiB，首字中位数两轮平均 1061 → 1000 ms，验证步间隔 P95 两轮平均 221 → 213 ms。[长答](long.tsv)实发 256 个，计时 255 个，只有一个独立提示，不外推到所有长上下文。达到单路 15 的阶段目标，未达 20。与外部引擎未做同机对跑。

```powershell
$env:K90=42
node $r/run.cjs speeda3 longa1
$env:K90=39
node $r/run.cjs speedp3 longp1 longp2 speedp4
$env:K90=42
node $r/run.cjs longa2 speeda4
node $r/report.cjs speeda3 speedp3 speedp4 speeda4
node $r/report.cjs longa1 longp1 longp2 longa2
```

## 固定质量与实际四路

[固定题集](../../0087-iq3.tsv)以[原有答案](../0087-iq3/answers.json)去掉首尾空白及尾部 EOS 后严格匹配。[基线](fixeda1.txt)、[候选](fixedp1.txt)均 28/32，遗留 ID 4、8、25、26，新增 0、修复 0，逐 token 和停止原因一致。[质量统计](fixed.json)。新性能题的输出等价仅用于对照，不计入这套正确率。

```powershell
$env:K90=42
node $r/run.cjs fixeda1 multia1
$env:K90=39
node $r/run.cjs fixedp1 multip1 multip2
$env:K90=42
node $r/run.cjs multia2
Remove-Item Env:K90
node $r/report.cjs multia1 multip1 multip2 multia2
node $r/audit.cjs
```

[四路合计](multi.json)，8 批，每批 4 条，按原始 ID 和不同上限运行。a [18.184](multia1.txt) / [17.682](multia2.txt)，p [18.862](multip1.txt) / [18.727](multip2.txt)，两轮合并 17.929 → **18.795 token/s**（+4.83%）。含首字 7.966 → 8.097，批首字中位数两轮平均 3804 → 3742 ms，验证步间隔 P95 两轮平均 358 → 348 ms，设备峰值 6377 → 6618 MiB。每路的输出和停止原因与同题单路一致。并发目标 25 未达，未测本版 2 路、满 8 路、持续到达、取消或会话隔离。

[审计输出](audit.txt)和[脚本](audit.cjs)核对 28 份日志，含首次和反向对照、预期浮点差异、分组输入、生成 ID、EOS 及有效配置。未调整默认值，建议在本机同精度单路优先试 p。下轮按并发宽度拆分 CPU 专家和读盘等待。
