# 0071 全 Q8 首字前后分段调度

2026-12-20，dev 9337812 工作区，诊断完成，分段调度默认关闭。只用独立实验引擎。承接 [0070 的等待诊断](../0070-q8-fence/README.md)及 [0068 冷专家实验](../0068-q8-cold/README.md)。0068 全程回调在单路短题负收益，长答略有收益。本轮检验仅在首字后启用冷专家读取线程计算的效果，首字前仍由原计算池处理。计数包含目标模型主路径，首字前包含提示处理及首个生成步。时间分项有嵌套，不相加。

## 结果

[四轮逐题统计](round4.json)与[合并结果](summary.json)。各轮 32 个请求的输入、输出 token 和停止原因一致。两轮合计每组首字后生成 1344 个 token。各轮日志首行包含完整参数。[静态依赖](dependents.txt)可见 D3D12 和 DXGI，未发现 CUDA。未另采集动态模块。

| 单路全 Q8 | 合计 token/s | 上限 16 | 上限 64 |
|---|---:|---:|---:|
| [原方式 1](q8-k42s96-mixed-off1.txt) | 15.15 | 15.16 | 15.15 |
| [首字后回调 1](q8-k42fs96-mixed-decode1.txt) | 15.02 | 14.48 | 16.02 |
| [首字后回调 2](q8-k42fs96-mixed-decode2.txt) | 13.90 | 13.39 | 14.83 |
| [原方式 2](q8-k42s96-mixed-off2.txt) | 14.45 | 14.53 | 14.31 |

两轮合并 14.79→14.44（−2.39%），上限 16 为 14.84→13.92（−6.20%），上限 64 为 14.72→15.40（+4.65%）。含输入 8.84→8.55，含启动 7.90→7.67。首字中位 1.023→1.041 秒，解码步 P95 207.17→205.89 ms，进程峰值约 15.66 GiB，整卡显存采样峰值 6282→6278 MiB。分段计时保留，回调不设为默认。64 上限仅四题，复用前需用更多独立 128、256 上限题验证。

原方式的两轮首字前 68.40 秒中冷专家等待 15.88 秒（23.22%），生成 90.86 秒中占 10.70 秒（11.77%）。生成时等热点 3.38 秒。候选首字前 23298 次未命中均未触发回调，首字后 16022 次全部触发。生成阶段回调等待含计算，合计 14.18 秒。未达单路 20。未测并发、隔离、其他精度、来宾和长上下文。

沿用 8945HX、32 GB DDR5-5200、5070 Laptop 8 GB，单路 10 线程、42 热点、96 槽，关闭 GPU 轮询。命令 tools/Build-Qwen4Dx.cmd phase，node tools/New-InferenceSet.cjs phase71。先与历史四题核对，32 道新题中按原顺序取前四个 long 上限 64，其余上限 16。ABBA 交替对照，分组报告，保留 EOS，不作长期吞吐验收。

## 实现和核对

- [联合推理](../../../../../aios-inference-lab/src/host/qwen4/waves/joint.rs)按原有 first 时间点保存当前请求的统计快照，后续步标为生成。每个请求重新开始统计。AIOS_LAB_PHASE_STATS=1 输出 phase 行。pre 包含首个输出步，gen 包含后续步。只覆盖目标模型的主路径，草稿时间沿用联合推理已有计时。
- [调度](../../../../../aios-inference-lab/src/host/qwen4/model/schedule.rs)与[读取](../../../../../aios-inference-lab/src/host/qwen4/expert.rs)在 GPU 热点有效时支持 AIOS_LAB_COLD_FUSE=decode。原有 0 关闭、1 全程启用的语义保留。只有首字后才调用读取线程上的计算回调。原方式的 wait 是主线程等待读取任务，decode 方式的生成阶段 wait 包含等待回调完成，两者都非设备纯读盘耗时。[热点等待](../../../../../aios-inference-lab/src/host/qwen4/dx12/hot.rs)是主线程接收 GPU 结果时阻塞的时间。wait 和 hot 都已计入 moe，不能再叠加。原 CPU 标签 dc99050 保持冻结。
- [构建](build.txt)成功，[原生测试](test.txt)通过 91 项、忽略 6 项，保留已有未使用方法警告。新增首字前后策略测试通过。[冻结摘要](freeze.csv)包括实验程序、DLL、权重清单、路由和核心源码。用[还原补丁](restore-70.patch)在 output/35-lab-phase/restore-check 副本复原 6 个文件，首次校验遇到上一版清单含重复的构建脚本路径，核实两条哈希相同后按路径去重并按需恢复 LF，[6 份摘要](restore-70.sha256)与 0070 记录及 0068 joint.rs 一致。
- 使用同一随机种子 phase71。生成器先遇到[运动中等题耗尽](generate.txt)，补题后遇到[办公中等题耗尽](generate2.txt)，两类各补 5 个场景，只在既有候选全部用尽后参与抽取。留存[原生成器](generator-before.cjs.txt)、[第二版摘要](generator.csv)、[第三版摘要](generator3.csv)和[第三次生成](generate3.txt)。[原始 32 题](../../0071-phase71.tsv)保持顺序及题面，[单路输入](mixed.tsv)的 64 上限题号为 1、5、12、14。只调整输出上限，没有按速度挑选。
- [历史四题](q8-k42fs96-quick-decode.txt)与[历史纯 CPU](../0068-q8-cold/q8-bs96-quick-a.txt)逐题核对输入、输出 token 与停止原因全部一致。首字前回调为 0，首字后 1353 次，见[分段记录](quick.json)。本轮未重新同步复算 GPU 各投影。
- [启动器](run.cjs)清除继承的 AIOS 变量，单个进程处理 32 个请求。参数见各 txt 首行，实际环境见日志。Q8_0，FP32 KV，VNNI Q16，自动深度 Q8 MTP，分块预填充，公共头 16。D3D12 词表、5670 MiB 热点，关闭旧 GPU 入口、预读、预加载、权重映射、混合精度和向量选词。进程间不清系统文件缓存。同名 CSV 为 500 毫秒间隔整卡采样，不用异常功率读数推算能效。
- [执行顺序](suite.cjs)、[逐轮检查](check.cjs)和[汇总](summary.cjs)。同一程序四次独立启动。逐题核对两段合计、冷专家回调、GPU 等待、模型输入、输出及停止原因。以总解码 token 除以总解码秒数。回放在同层级新目录放置四份 cjs，保留历史输入和题集，独占创建日志。仓库根 PowerShell 命令如下。

```powershell
$d='docs/benchmark/inference-sets/records/0071-q8-phase'
.\tools\Build-Qwen4Dx.cmd phase
if ($LASTEXITCODE) { throw 'build failed' }
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --manifest-path aios-inference-lab/Cargo.toml --target-dir output/35-lab-phase --release --offline --locked
if ($LASTEXITCODE) { throw 'tests failed' }
node "$d/suite.cjs"
if ($LASTEXITCODE) { throw 'suite failed' }
node "$d/summary.cjs" > "$d/summary.json"
```
