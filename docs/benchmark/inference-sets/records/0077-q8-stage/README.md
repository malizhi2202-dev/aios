# 0077 全 Q8 分阶段保护 CPU 专家

**保留实验开关，默认沿用每层 96 槽的原 LRU。** 单路 32 题八轮合计从 13.49 到 13.62 token/s（+0.97%）。首测正反两对均快，追加反序复测整体慢 0.75%。生成未命中稳定减少 1.88%，速度收益未稳定复现。没有达到全 Q8 单路 20 token/s。

## 八轮结果

首测 [ABBA](summary.json) 的生成速度为 13.33→13.69 token/s（+2.71%）。同题反序 [BAAB](all.json) 为 13.65→13.55（-0.75%）。按相邻两轮配对，四次变化依次为 +2.02%、+3.41%、+0.52%、-2.00%。每种策略四轮共 2,432 个首字后 token。速度按总解码量除以总解码时间计算。重复测量的独立题目仍为 32 道。

| 顺序与原始日志 | 总生成 token/s | 16 上限 | 32 上限 | 冷读等待 ms/token |
|---|---:|---:|---:|---:|
| [1 原 LRU](q8-k42s96-mixed-off1.txt) | 13.35 | 13.12 | 13.71 | 10.02 |
| [2 分阶段](q8-k42zs96-mixed-stage1.txt) | 13.62 | 13.42 | 13.93 | 9.94 |
| [3 分阶段](q8-k42zs96-mixed-stage2.txt) | 13.75 | 13.58 | 14.01 | 9.98 |
| [4 原 LRU](q8-k42s96-mixed-off2.txt) | 13.30 | 13.23 | 13.40 | 10.23 |
| [5 分阶段](q8-k42zs96-mixed-stage3.txt) | 13.59 | 13.55 | 13.64 | 10.05 |
| [6 原 LRU](q8-k42s96-mixed-off3.txt) | 13.52 | 13.33 | 13.80 | 10.23 |
| [7 原 LRU](q8-k42s96-mixed-off4.txt) | 13.78 | 13.57 | 14.10 | 9.82 |
| [8 分阶段](q8-k42zs96-mixed-stage4.txt) | 13.51 | 13.35 | 13.74 | 9.84 |
| 原 LRU 合并 | 13.49 | 13.31 | 13.75 | 10.08 |
| 分阶段合并 | 13.62 | 13.48 | 13.83 | 9.95 |

[八轮逐题记录](round8.json)通过[检查器](check.cjs)和[汇总校验](all.cjs)。每轮实际输入 27 至 50 token，输出 640 个，全部到上限。输入、输出 token、停止原因和各深度 MTP 提议与采纳数一致。每轮 MTP 提议 357 个、采纳 273 个。候选每轮首字前有 11,076 次、生成有 7,706 次选择了不同于当前 LRU 队尾的淘汰项。

| 指标 | 原 LRU | 分阶段 | 变化 |
|---|---:|---:|---:|
| 首字前未命中 / 轮 | 13851 | 12859 | -7.16% |
| 生成未命中 / 轮 | 9426 | 9249 | -1.88% |
| 总未命中 / 轮 | 23277 | 22108 | -5.02% |
| 首字 P50 秒 | 1.14 | 1.09 | -4.33% |
| 首字 P95 秒 | 1.94 | 1.92 | -0.99% |
| 生成 ms/token | 74.15 | 73.43 | -0.96% |
| 生成 CPU 命中计算 ms/token | 12.13 | 12.01 | -0.96% |
| 生成冷读等待 ms/token | 10.08 | 9.95 | -1.25% |
| 生成 GPU 热点等待 ms/token | 3.05 | 3.43 | +12.57% |
| 生成 MoE 合计 ms/token | 32.05 | 32.05 | +0.00% |
| 生成步间隔 P95 ms | 218.68 | 219.57 | +0.40% |
| 含输入 token/s | 7.67 | 7.83 | +2.09% |
| 含启动 token/s | 6.84 | 6.95 | +1.59% |
| 平均每轮 CPU 秒 | 492.35 | 485.18 | -1.46% |
| 平均每轮墙钟秒 | 93.52 | 92.05 | -1.57% |
| CPU 折算 % | 16.45 | 16.47 | +0.11% |
| 整卡利用率 % | 7.79 | 7.81 | +0.25% |
| 进程峰值 GiB | 15.68 | 15.68 | +0.00% |
| 整卡峰值 MiB | 6519 | 6424 | -1.46% |

[分题统计](detail.json)按同题各四次合并，20 题生成速度上升，26 题首字更快。生成未命中下降 25 题，持平 1 题，增加 6 题。各轮第一题单独计算为 10.88→10.92 token/s，余下 31 题为 13.57→13.70（+0.99%）。主结果保留全部请求。

CPU 按 32 逻辑处理器和含启动墙钟折算。GPU 使用整卡采样，同名 CSV 保存原始数据。MTP 每步可输出多个 token。MoE 合计已包含命中计算、冷读等待和热点等待。未测多路、长上下文、128/256 长答、工作区隔离、其他精度、来宾或外部排名。

按原题号，生成未命中增加的是 7、8、10、14、22、27。生成变慢的是 8、9、10、11、13、14、16、20、22、26、27、30。首字变慢的是 0、8、13、16、27、28。未发现输出差异。性能波动不能视为逐题质量变化。

候选生成冷读等待每 token 少约 0.13 ms，同时 GPU 热点等待多约 0.38 ms，MoE 合计在两侧均约 32.05 ms。现有结果无法确定后者变动的原因。达到每秒 20 token 需要将每 token 总耗时降到 50 ms，距离候选还有 23.43 ms。即使其余成本不变且冷读等待全消失，也仍超过 50 ms。下一步先分解 MoE 之外的注意力、状态更新和投影耗时，核对 CPU 与 GPU 等待重叠情况。若再测缓存策略，应把首字与生成收益分开验收，使用独立题集。

## 校准与策略

2026-12-20，dev 9337812 工作区，Windows，Ryzen 9 8945HX、32 GB、RTX 5070 Laptop 8 GB。纯 CPU 路线冻结于 dc99050。0076 分层容量减少了首字前未命中，但首字后增加 2.10%。本轮把每层 CPU 缓存固定为 96 槽，GPU 热点固定为 42 个。只改变淘汰顺序。先取出命中项，需要替换时从最久未用的一端找未保护专家，全部受保护则回退原 LRU。切换阶段不搬权重。首字前含提示处理与第一步，之后计生成。

[首次构建](build.txt)和[测试](test.txt)后，用 [0075 的 32 题](../0075-q8-hits/mixed.tsv)采集去除 GPU 热点后实际分组的 CPU 路由。首次校准的实机输入输出和分阶段计数与 0075 一致，但[离线回放失败](screen.txt)。第一题首字前回放 668 次未命中，实测 477，公共前缀 16 个位置已由非联合路径填充部分缓存。保留[第一版分析](first-plan.cjs.txt)、[原路由](routes.bin)、[冻结清单](freeze.csv)和[首次日志](q8-k42s96-mixed-trace.txt)。stage2 在每层首次进入联合调度时补录 LRU 顺序，初始每层有 30 至 77 项。[新路由](routes2.bin)剔除初态后事件与第一版逐字节相同。[校准日志](q8-k42s96-mixed-trace2.txt)中 19,720 个层事件回放后，32 题两阶段的命中、未命中均与实机一致。

[回放脚本](plan.cjs)用前 16 题按路由位置数分层统计频率，后 16 题筛选 0、16、32、48、64 个保护名额的 25 种组合。按生成未命中乘四再加首字前未命中排序，首字前增幅上限 5%，同分优先少保护。[完整离线表](plan.json)中部分结果如下。

| 每层保护数，首字前 / 生成 | 首字前未命中 | 生成未命中 | 加权分，越低越好 |
|---|---:|---:|---:|
| 0 / 0 | 5484 | 4591 | 23848 |
| 64 / 0 | 5194 | 4603 | 23606 |
| 0 / 32 | 5460 | 4566 | 23724 |
| 0 / 64 | 5464 | 4524 | 23560 |
| 64 / 32 | 5182 | 4588 | 23534 |

64 / 32 入选，首字前少 302 次，生成只少 3 次。单看生成，0 / 64 少 67 次，此项仅为离线参考。按入选名额使用全部 32 题重算[首字前频数](pre.tsv)和[生成频数](gen.tsv)，冻结[每层保护名单](protect.tsv)及[摘要](policy.csv)。正式测试关闭路由记录，新题不参与校准。要求输出和停止原因一致、正反两组生成均提速且生成未命中下降才扩大验证。

## 环境与检查

- [stage2 构建](build2.txt)和[原生测试](test2.txt)使用 native release，98 通过、6 忽略，原有 submitted_tokens 未使用警告。[冻结清单](freeze2.csv)记录源码、程序、权重清单及脚本摘要。保留[恢复 0076 的补丁](restore-76.patch)和[原摘要](restore-76.csv)。
- [静态依赖](dependents2.txt)与[第一轮候选进程模块](modules-23336.csv)核对，采样中 61 个模块含自研 aios_dx12.dll、D3D12、DXGI，未见 CUDA 或第三方推理引擎。nvidia-smi 仅用于每 500 ms 采样整卡状态。
- [历史四题](q8-k42zs96-quick-stage.txt)的 64 个输出 token 和停止原因与 [0068](../0068-q8-cold/q8-v42fs96-quick-a.txt)相同。[第一次出题](generate.txt)排障 medium 用尽，[第二次](generate2.txt)网络 medium 用尽。保留[原生成器](generator-before.cjs.txt)、[第二版](generator2.cjs.txt)、[最终摘要](generator3.csv)。仅在题池用尽时各补 6 道候选，[同种子生成](generate3.txt)了[新题](../../0077-stage77.tsv)。[实际输入](mixed.tsv)保持原序，24 题上限 16，8 题上限 32。检查归一化后无重复。
- 全 Q8_0，单路 10 线程、公共头 16、分块预填充、FP32 KV、VNNI Q16、Q8 MTP 自动深度，D3D12 词表及热点。关闭预读、预加载、映射、混合精度、轮询、读线程回调、GPU 草稿、单冷专家按行切分、小批次命中并行和分层容量。每轮重启，保留系统文件缓存。两侧同开计时，同一二进制，仅 B 设 AIOS_LAB_STAGE_CACHE 为本轮 protect.tsv。原始日志首行和[启动器](run.cjs)提供参数。

- 在独立副本核对[还原结果](restore-test.csv)。本机 Git 默认 core.autocrlf=true，第一次应用补丁后 4 个文件为 CRLF，与原 LF 版本的文件摘要不同，统一换行后内容均相同。另建副本用 git -c core.autocrlf=false apply 应用后 4 个摘要完全一致。未对工作区源码应用还原补丁。
- 反序复测使用[相同参数和首测结果摘要](order.csv)，执行[反序脚本](repeat.cjs)与[八轮汇总](all.cjs)。[逐题分析脚本](detail.cjs)独立拆分了各轮第一题及余下题目。关闭实验时不设置 AIOS_LAB_STAGE_CACHE 和 AIOS_LAB_STAGE_TRACE。

## 复现

初版命令为 tools/Build-Qwen4Dx.cmd stage、下方同一测试命令改用 output/35-lab-stage、node 本目录/first-run.cjs.txt q8-k42s96-mixed-trace、node 本目录/first-plan.cjs.txt。首次运行用 run.cjs、plan.cjs 文件名，归档时加了 first- 和 .txt。原始出题命令为 node tools/New-InferenceSet.cjs stage77。

复测可复制本目录的 cjs 与 routes.bin 到同级空目录，使用已归档的新题，更换下方目录变量。原始记录不覆盖。原目录可单独执行带 --check 的校准复核与summary.cjs、all.cjs 和 detail.cjs（在原目录执行时省略输出重定向）。

```powershell
$d='docs/benchmark/inference-sets/records/0077-q8-stage'
.\tools\Build-Qwen4Dx.cmd stage2
if ($LASTEXITCODE) { throw 'build failed' }
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --manifest-path aios-inference-lab/Cargo.toml --target-dir output/35-lab-stage2 --release --offline --locked
if ($LASTEXITCODE) { throw 'tests failed' }
node "$d/run.cjs" q8-k42s96-mixed-trace2
if ($LASTEXITCODE) { throw 'trace failed' }
node "$d/plan.cjs"
if ($LASTEXITCODE) { throw 'replay failed' }
node "$d/plan.cjs" --check
if ($LASTEXITCODE) { throw 'plan failed' }
node "$d/smoke.cjs"
if ($LASTEXITCODE) { throw 'smoke failed' }
node "$d/suite.cjs"
if ($LASTEXITCODE) { throw 'suite failed' }
node "$d/repeat.cjs"
if ($LASTEXITCODE) { throw 'repeat failed' }
node "$d/summary.cjs"
node "$d/all.cjs" > "$d/all.json"
node "$d/detail.cjs"
```
