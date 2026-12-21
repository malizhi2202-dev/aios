# 0076 全 Q8 按层分配专家缓存

**不设为默认。** 同一批新题连续八轮中，按层分配的总生成速度高 2.45%，但反转运行顺序后低 2.00%，并且每轮首字后的缓存未命中增多。维持每层 96 槽。后续若分开统计预填充与解码路由，可用独立校准集重新评估两阶段容量，验证集禁止参与校准。

筛选结果为 19,133→17,744（−7.26%），通过。真机沿用 0075 原调度，关闭命中专家并行，单独切换 AIOS_LAB_LAYER_SLOTS，实际分配须等于离线计算且总量不变。要求历史四题和新题输出一致、正反解码均提升、生成未命中下降才作为候选。命令 tools/Build-Qwen4Dx.cmd slots、native cargo test、node 本目录/smoke.cjs、node tools/New-InferenceSet.cjs slots76、node 本目录/suite.cjs。

0074 原方式每 token 冷读等待 10.26 ms，0066 加到每层 112 个槽超过内存保护预算。只用 [0066 的历史路由校准表](../0066-q8-hot/routes.tsv)，固定每层 42 个 GPU 热点、40 层共 3,840 个 CPU 缓存槽。每层先留 64 个，按边际历史频次分配剩余槽，上限 128 个。频次相同时先取较浅排名，再取较小层号。[离线计算](plan.cjs)按[历史排名范围之外的路由量](plan.json)较固定 96 减少至少 5% 筛选。静态覆盖仅供筛选，不能等同于实际 LRU 未命中或提速。

## 八轮结果

实际输入为 26 至 47 token。第 26 号翻译题生成 2 个 token 后 EOS，其他 31 题到上限。每轮共 626 个输出 token，扣掉各题首字计 594 个，每种策略四轮共 2,376 个。按总解码量除以总解码时间。八轮输入、输出 token、停止原因、各深度 MTP 提议和采纳量一致。[首次汇总](summary.json)、[八轮逐题](round8.json)及[八轮合并](all.json)。

| 顺序 | 合计 token/s | 16 上限 | 32 上限 |
|---|---:|---:|---:|
| [固定 1](q8-k42s96-mixed-off1.txt) | 14.55 | 14.38 | 14.81 |
| [按层 1](q8-k42ls96-mixed-layer1.txt) | 14.87 | 14.36 | 15.64 |
| [按层 2](q8-k42ls96-mixed-layer2.txt) | 14.70 | 14.31 | 15.28 |
| [固定 2](q8-k42s96-mixed-off2.txt) | 13.10 | 12.68 | 13.73 |
| [按层 3](q8-k42ls96-mixed-layer3.txt) | 13.85 | 13.31 | 14.70 |
| [固定 3](q8-k42s96-mixed-off3.txt) | 13.99 | 13.53 | 14.67 |
| [固定 4](q8-k42s96-mixed-off4.txt) | 14.15 | 13.66 | 14.91 |
| [按层 4](q8-k42ls96-mixed-layer4.txt) | 13.72 | 13.33 | 14.31 |
| 固定合并 | 13.93 | 13.53 | 14.52 |
| 按层合并 | 14.27 | 13.81 | 14.96 |

四次相邻配对变化为 +2.15%、+12.23%、−0.95%、−3.05%。首次 ABBA 为 13.79→14.78，追加 BAAB 为 14.07→13.79。两组均使用同一 32 题，重复测量不能扩大独立样本数。16 和 32 上限短输出均未完成 128/256 长答或单路 20 token/s 目标验收。

| 四轮合计或均值 | 固定 | 按层 |
|---|---:|---:|
| 每轮首字前未命中 | 12,152 | 11,627 |
| 每轮生成阶段未命中 | 7,855 | 8,020 |
| 每轮总未命中 | 20,007 | 19,647 |
| 生成冷读等待 ms/token | 11.58 | 11.60 |
| 生成 MoE ms/token | 31.66 | 31.66 |
| 含输入 / 含启动 token/s | 7.71 / 6.84 | 8.02 / 6.96 |
| 首字 P50 / P95 秒 | 1.145 / 1.856 | 1.082 / 1.744 |
| 生成步 P95 ms | 211.22 | 207.55 |
| 每轮 CPU 秒 / 墙钟秒 | 463.27 / 91.58 | 457.58 / 90.00 |
| CPU 折算 / 整卡利用率 | 15.81% / 7.93% | 15.89% / 8.11% |
| 进程峰值 GiB / 整卡峰值 MiB | 15.66 / 6377 | 15.66 / 6566 |

实际未命中首字前 −4.32%，首字后 +2.10%，合计 −1.80%。四次按层运行逐层峰值都等于上限，最小 64、最大 121。[首次占用与逐题未命中](occupancy.json)由[独立核对程序](occupancy.cjs)读取原始日志生成。原[检查器](check-frozen.cjs.txt)对逐层峰值做了边界检查，但在 JSON 同名字段处被进程峰值覆盖。已去掉多余字段，逐层峰值另存，并由[八轮脚本](all.cjs)直接从每次日志校验。CPU 按 32 逻辑处理器及含启动时间折算。GPU 取同名 CSV 每 500 ms 有效整卡采样均值。MTP 一步可生成多 token。未测多路、长上下文、隔离工作区、其他精度、来宾或外部排名。

## 预检与复现

首次 ABBA 为 13.79→14.78（+7.22%），两次固定基线为 14.55、13.10。生成未命中 +2.10%，未满足预设条件。为估计顺序和整机状态变化的影响，另行登记同题 BAAB。命令 node 本目录/repeat.cjs，保留所有八轮。只复核速度，未命中条件不变。

2026-12-20，dev 9337812 工作区，Ryzen 9 8945HX、32 GB、RTX 5070 Laptop 8 GB，Windows CPU＋GPU。原 CPU 路线冻结于 dc99050。实验版在初始化时按同一份历史路由表计算每层上限，运行中缓存内容仍按原 LRU 更新。仅用于全 Q8 热点 42、平均 CPU 槽 96、未开启其他再平衡器的独立路径。

- [构建](build.txt)、[原生测试](test.txt)使用 native release，96 通过、6 忽略，原有 submitted_tokens 未使用警告。新增测试覆盖并列频次与极端倾斜时的总额和上下限。[静态依赖](dependents.txt)和[第二轮候选模块](modules-28248.csv)核对，采样中 61 个模块含自研 aios_dx12.dll、D3D12、DXGI，未见 CUDA 或第三方推理引擎。nvidia-smi 仅采样。
- 运行前[检查器语法检查](syntax-before.txt)发现[旧脚本](check-before.cjs.txt)复用 limits 变量，改成 outputCaps 后[六份脚本检查通过](syntax.txt)。[冻结清单](freeze.csv)含源码、程序、模型清单、分词器、运行脚本。独立副本中已验证[还原 0075 补丁](restore-75.patch)及[原文件哈希](restore-75.csv)。
- [历史四题](q8-k42ls96-quick-layout.txt)中各层容量与计划一致，输入、输出 64 个 token 和停止原因与[0068](../0068-q8-cold/q8-v42fs96-quick-a.txt)一致。[首次出题失败](generate.txt)，科普 medium 用尽，保留[原生成器](generator-before.cjs.txt)。仅耗尽时加入六题，[新摘要](generator2.csv)，[原种子重试](generate2.txt)得到[原题](../../0076-slots76.tsv)。[实际输入](mixed.tsv)按原序单路执行，长输入组 8 题上限 32，其余 24 题上限 16。
- 全 Q8_0、单路 10 线程、公共头 16、分块预填充、FP32 KV、VNNI Q16、Q8 MTP 自动深度，D3D12 词表及热点。关闭预读、预加载、映射、混合精度、轮询、读线程回调、GPU 草稿、单冷专家按行切分和小批次命中并行。每轮重启，保留系统文件缓存。两侧同开计时，AIOS_LAB_LAYER_SLOTS 依次为 0、1、1、0。原始日志首行和[启动器](run.cjs)提供参数。

原始出题命令为 node tools/New-InferenceSet.cjs slots76。复跑直接使用归档题集，把本目录 cjs 复制到同层空目录并相应修改目录名，避免覆盖原始结果。原目录可单独运行末三条命令复核。

```powershell
$d='docs/benchmark/inference-sets/records/0076-q8-slots'
node "$d/plan.cjs" > "$d/plan.json"
.\tools\Build-Qwen4Dx.cmd slots
if ($LASTEXITCODE) { throw 'build failed' }
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --manifest-path aios-inference-lab/Cargo.toml --target-dir output/35-lab-slots --release --offline --locked
if ($LASTEXITCODE) { throw 'tests failed' }
node "$d/smoke.cjs"
if ($LASTEXITCODE) { throw 'verification failed' }
node "$d/suite.cjs"
if ($LASTEXITCODE) { throw 'suite failed' }
node "$d/repeat.cjs"
if ($LASTEXITCODE) { throw 'repeat failed' }
node "$d/summary.cjs"
node "$d/occupancy.cjs"
node "$d/all.cjs"
```
