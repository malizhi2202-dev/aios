# 0068 全 Q8 冷专家读完即算

接续 [0067 固定 42 个热点](../0067-q8-room/README.md)，dev 9337812 工作区。实验仅涉及独立实验引擎的全 Q8 混合推理。对照在整批冷专家读取完成后计算，候选在每个专家的两个缓冲区就绪后直接由读取线程算完，最后按原顺序汇总。实测是否降低解码和进程耗时。固定每层 42 个 GPU 热点、96 个 CPU 槽，单路 10 线程，四路 8 线程。先做逐位核对，再跑历史长题和新题的正反对照。命令为 tools/Build-Qwen4Dx.cmd cold、node tools/New-InferenceSet.cjs cold68 及本目录 run.cjs。先验证等价，保留中断和负结果。

## 设计与验证范围

- Windows x64，Ryzen 9 8945HX，32 GB DDR5-5200，RTX 5070 Laptop 8 GB。Qwen4-35B-A3B 全 Q8_0，VNNI Q16、FP32 KV、联合解码、Q8 MTP 自动深度、按块预填充。不开局部 Q4、残差补偿、预读、预加载、向量选词、权重映射或旧 GPU 输出层。除纯 CPU 核验外均用自研 D3D12 词表和每层 42 个热点专家，采用 [0063 统计的路由档案](../0066-q8-hot/routes.tsv)，热点缓冲为 5670 MiB。长题公共头 0，短题 16。对照与候选共用同一可执行程序与 DLL。
- 新 [读取模块](../../../../../aios-inference-lab/src/host/qwen4/expert.rs)在独立目录，以冻结的 dc99050 源文件为起点。新增可选读后处理回调。每批最多 12 个冷专家，每个专家的两个读取线程仍各读一块，down 线程通过容量为 1 的独立通道交给 gate 线程，后者直接执行原来的 tiled Q8 计算。缓冲区和输入行的副本随任务移动，结果带回专家对象，不跨线程借用临时张量。无新增常驻线程池，每次未命中多出通道、任务和输入拷贝开销。
- [调度器](../../../../../aios-inference-lab/src/host/qwen4/model/schedule.rs)只在 `AIOS_LAB_COLD_FUSE=1` 且已启用全 Q8 GPU 热点时分发新任务，默认关闭。仅计算真实路由，每批冷专家的 CPU 计算能与其他读取、共享分支、缓存命中计算和 GPU 重叠。保留每 8 个位置分块、缓存回填顺序及原路由加权顺序。旧路径等整批读完后再调工作线程池计算。两条路径均在本层所有结果就绪后合并，未改变 GPU 上下行操作或实现跨层预取。
- `cold_jobs` 为走新路径的专家未命中数，`cold_rows` 为对应路由行数，`cold_joins` 为批次数。`cold_compute_ms` 累加多个线程的计算时间，`cold_join_ms` 从主线程处理完缓存命中到取完本批结果，包含尚未完成的 IO、计算与结果交接。候选的 `wait_ms` 包含该等待，对照的 `wait_ms` 只等待读取，二者不可直接当成读盘时长比较。GPU 工作线程的忙碌时间也包含传输和 CPU 中间运算。所有重叠指标不得相加。
- [构建日志](build.txt)、[冻结摘要](freeze.csv)、[源码、脚本与题集摘要](source.sha256)、[导入表](dependents.txt)、[PID 14448 模块采样](q8-v42fs96-quick-a-modules.txt)。模块中见本机 aios_dx12.dll、D3D12、DXGI 和系统驱动，未检出 CUDA、cuDNN、cuBLAS、TensorRT、ONNX Runtime 或 PyTorch。原纯 CPU 工作树保持冻结，独立程序从 Git 中提取 33 个基础模块，13 个实验模块来自独立目录。[回放 0067](restore-67.patch) 只用于单独副本，在副本中应用该补丁可还原调度和构建入口、移除本轮独立覆盖的读取模块，下次 prepare 从冻结对象读取该模块。
- [普通构建检查](portable3.txt)通过，保留 Mutex 未使用警告。[原生测试](native3.txt) 90 通过、6 忽略，保留 submitted_tokens 未使用警告。新增测试在同一读取通道上先提交两次回调，再执行普通读取，检查 ID、数据和结果通道。
- 先冻结程序，再用种子 cold68 生成新题。[首次生成](generate.txt)遇到环保中等题用尽，在 [原生成器](generator-before2.cjs.txt) 的历史候选池耗尽后补充食堂减废、节水、投放提示、餐具归还和办公室节电五个新场景。[原种子第二次生成](generate2.txt)选到市集餐具归还。按 NFKC 规范化与历史题去重。[原题](../../0068-cold68.tsv)、[固定上限为 16 的 32 题](short.tsv)、[前四题](quick.tsv)。前四题也进入正式整组，不能视作独立留出。按题面长度、任务类型和工作区安排出题，当前入口按指定宽度重组，未验证工作区隔离或服务公平性。另以 [0050 的历史 256 上限](../0050-accept/long.tsv)核对完整长回答，单独计分。
- [四题 CPU](q8-bs96-quick-a.txt)与[开启逐位复算](q8-v42fs96-quick-a.txt)输入、token 和停止原因一致。CPU 同步复算 29195 个热点向量、89687040 个投影值和 18127360 个词表分数，逐位一致。3626 次冷专家未命中全部走新路径，共 4370 行、1227 批。[核验结果](quick.json)中的速度包含复算开销，不计成绩。

## 复现步骤

仓库根 PowerShell，已备好本机模型、分词器和离线编译工具。新题只生成一次，原始命令 `node tools/New-InferenceSet.cjs cold68`。复测沿用已归档短题。每个标签对应同名 txt，第一行给出清理所有 AIOS 变量后实际设置的参数，末行是状态和进程耗时。日志为独占创建，回放使用同级独立副本，保留脚本和 TSV，避免原日志重名。按下方顺序一次运行一个推理进程，不主动清理 Windows 文件缓存。

```powershell
$d='docs/benchmark/inference-sets/records/0068-q8-cold'
.\tools\Build-Qwen4Dx.cmd cold
if ($LASTEXITCODE) { throw 'Build failed' }
$env:RUSTFLAGS=$null
node aios-inference-lab/prepare.cjs
cargo check --manifest-path aios-inference-lab/Cargo.toml --offline --locked --target-dir output/35-lab-portable
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --manifest-path aios-inference-lab/Cargo.toml --target-dir output/35-lab-cold --release --offline --locked
node "$d/run.cjs" q8-bs96-quick-a q8-v42fs96-quick-a
node "$d/check.cjs" q8-bs96-quick-a q8-v42fs96-quick-a
node "$d/run.cjs" q8-k42s96-long-a q8-k42fs96-long-a q8-k42fs96-long-b q8-k42s96-long-b
node "$d/check.cjs" q8-k42s96-long-a q8-k42fs96-long-a q8-k42fs96-long-b q8-k42s96-long-b
node "$d/run.cjs" q8-k42fs96-four-a q8-k42s96-four-a q8-k42s96-four-b q8-k42fs96-four-b
node "$d/check.cjs" q8-k42fs96-four-a q8-k42s96-four-a q8-k42s96-four-b q8-k42fs96-four-b
node "$d/run.cjs" q8-k42s96-short-a q8-k42fs96-short-a q8-k42fs96-short-b q8-k42s96-short-b
node "$d/check.cjs" q8-k42s96-short-a q8-k42fs96-short-a q8-k42fs96-short-b q8-k42s96-short-b
node "$d/run.cjs" q8-k42s96-two-a q8-k42fs96-two-a q8-k42fs96-two-b q8-k42s96-two-b
node "$d/check.cjs" q8-k42s96-two-a q8-k42fs96-two-a q8-k42fs96-two-b q8-k42s96-two-b
node "$d/run.cjs" q8-k42fs96-eight-a q8-k42s96-eight-a q8-k42s96-eight-b q8-k42fs96-eight-b
node "$d/check.cjs" q8-k42fs96-eight-a q8-k42s96-eight-a q8-k42s96-eight-b q8-k42fs96-eight-b
node "$d/guard.cjs" mix-hv-quick q4-ev-quick
node "$d/summary.cjs"
node "$d/audit.cjs"
```

[运行器](run.cjs)中的 b 为 CPU，k42 为 GPU 词表与每层 42 个专家，v42 表示逐位核验，f 打开读完即算，s96 固定每层 96 个 CPU 缓存槽。长回答和单路新题为 10 线程，2 / 4 / 8 路为 8 线程。[检查器](check.cjs)核对批宽、权重、运行时调用、输入、输出及停止原因。[汇总脚本](summary.cjs)记录各轮并按总量合并。[审计脚本](audit.cjs)对照同批宽每波输出后的耗时与首字，检查路由量、未命中数、MTP 数量及跨宽度输出。最初的 [运行器](run-initial.cjs)、[检查器](check-initial.cjs)和[汇总脚本](summary-initial.cjs)支持单路与四路，补测二路和八路时仅扩展宽度列表与分析输出，未更换推理程序或题集。

单路生成取所有请求首字后的总 token 数除以解码时间之和。多路是同一波次各路首字后的总 token 数除以波次解码用时，结果为合计吞吐。含输入吞吐将预填充计入，墙钟另含加载、退出等成本，表中进程耗时为整次测试的两轮均值。首字以模型加载后收到请求开始计。P95 是多步 MTP 生成步之间的间隔。CPU 核数按累计 CPU 秒除以进程墙钟估计。nvidia-smi 仅监控，约每 500 ms 抽样一次，CSV 各列为时间、整卡利用率 %、已用显存 MiB、功率 W、温度 °C。包含启动和其他程序，可能漏掉短峰值。功率瞬时读数有异常，不评判能效。

## 实测结果

[分轮汇总](summary.json)及[逐波对照](audit.json)。32 题输入分别为 26 至 47 个 token，每题输出 16，每轮 512 个，首字之后计 480 个。历史长回答输入 67、输出 256，按 255 个解码 token 计速。每个配置各两轮，单路及两路先关后开再反序，四路和八路先开后关再反序。下表的百分比均相对同负载、同程序、同线程设置的关闭对照。

| 负载 | 关闭，首轮 / 复测 | 开启，首轮 / 复测 | 合并解码 token/s，关 → 开 | 变化 | 含输入 token/s，关 → 开 | 平均进程耗时 s，关 → 开 |
|---|---:|---:|---:|---:|---:|---:|
| [单路新题](short.json) | [15.42](q8-k42s96-short-a.txt) / [15.34](q8-k42s96-short-b.txt) | 14.91 / 15.04 | 15.38 → 14.97 | −2.6% | 8.02 → 7.86 | 72.74 → 73.95 |
| [单路 256 输出](long.json) | 14.10 / 14.94 | 14.67 / 15.03 | 14.51 → 14.85 | +2.3% | 11.64 → 11.79 | 30.25 → 30.33 |
| [2 路新题](two.json) | 18.77 / 19.03 | 19.24 / 19.44 | 18.90 → 19.34 | +2.3% | 9.31 → 9.48 | 64.47 → 62.85 |
| [4 路新题](four.json) | 23.94 / 23.40 | 22.22 / 24.05 | 23.67 → 23.10 | −2.4% | 10.48 → 10.23 | 57.73 → 58.82 |
| [8 路新题](eight.json) | 22.81 / 22.41 | [24.03](q8-k42fs96-eight-a.txt) / [23.93](q8-k42fs96-eight-b.txt) | 22.61 → 23.98 | +6.1% | 10.38 → 10.81 | 57.62 → 56.08 |

- 各宽度、各轮输入、输出 token 和停止原因一致。核对时注意不同宽度的 [请求和完成日志顺序](trace-order.json)不同。正式审计前将[按交错顺序比较的初稿](audit-before.cjs)改为分别比较完整请求序列和完整完成序列，保留每个 ID 和 token。长回答同时与 0066 第三版 CPU 的完整输出核对。对照和候选的路由量、GPU 分担量、MTP 尝试和接受数、缓存未命中数一致。
- 单路新题中开启后仅 30 / 64 个配对更快，首字平均 1.020 → 1.035 秒。两轮 P95 关为 195 / 198 ms，开为 210 / 200 ms。单路长回答两轮均更快，但首字平均 4.41 → 4.54 秒，合并进程时间没有改善。新题只有关闭时两轮解码均过 15，不能据此宣称长回答或其他题集均稳定达标。
- 2 / 4 / 8 路开启后分别有 18 / 32、8 / 16、8 / 8 波更快。8 路每轮 18874 次冷未命中、23048 行、3627 批，线程累计计算 5.79 秒，主线程等待整批结果 9.70 秒。整轮专家计算区间 22.62 → 21.79 秒。首字平均 7.02 → 6.84 秒，两轮生成步间隔 P95 由 686 / 676 降至 620 / 639 ms。此处 8 路的工作集采样峰值关和开均为 16.47 GiB，整卡采样显存峰值 6282 / 6278 MiB。当前实测支持在 8 路负载继续探索重叠计算。
- [防误启测试](guard.cjs)显式设置新开关，复用 0065 对照的四题，分别运行 [Q8＋局部 Q4](mix-hv-quick.txt) 和 [全 Q4](q4-ev-quick.txt)。均无 cold_jobs，新路径未介入，分别核对 20113920 和 52277760 个标量，逐题与同精度 CPU 一致。未做跨精度质量比较。

## 8 路线程扫描与复核

固定本轮二进制、GPU 42 个热点、96 个 CPU 槽和同一 32 题。保持读完即算开启。8 线程复用上面的两轮，10 / 12 / 16 线程追加正反顺序复测。先观察线程数，再对扫描中表现最好的 12 线程独立增加两轮开关对照，避免把所有收益归为读取策略。属于同题调参，未独立留出新题。

| 工作线程 | 两次解码 token/s | 合并解码 token/s | 含输入 token/s | 平均进程耗时 s | 平均占用 CPU 核近似值 |
|---|---:|---:|---:|---:|---:|
| 8 | 24.03 / 23.93 | 23.98 | 10.81 | 56.08 | 4.79 |
| 10 | 21.93 / 23.76 | 22.81 | 10.28 | 59.05 | 5.37 |
| 12 | [25.46](q8-k42fs96-eight-t12a.txt) / [24.63](q8-k42fs96-eight-t12b.txt) | 25.04 | 11.20 | 54.34 | 6.31 |
| 16 | 24.85 / 23.29 | 24.04 | 10.79 | 56.05 | 7.45 |

[扫描原始对照](threads.json)与[合并统计](threads-summary.json)。8 个进程输出逐 token 一致，命中、路由和 MTP 计数一致。12 线程合并略高于 25，第二轮低于 25。16 线程占用更多 CPU，但主线程等冷专家结果从 9.96 增至 12.23 秒，解码回落。不能凭两轮判定长期稳定性。复现实验使用同一目录变量。

```powershell
node "$d/run-threads.cjs" q8-k42fs96-eight-t10a q8-k42fs96-eight-t12a q8-k42fs96-eight-t16a q8-k42fs96-eight-t16b q8-k42fs96-eight-t12b q8-k42fs96-eight-t10b
node "$d/check-threads.cjs" q8-k42fs96-eight-a q8-k42fs96-eight-b q8-k42fs96-eight-t10a q8-k42fs96-eight-t12a q8-k42fs96-eight-t16a q8-k42fs96-eight-t16b q8-k42fs96-eight-t12b q8-k42fs96-eight-t10b | Set-Content "$d/threads.json"
node "$d/threads-summary.cjs"
node "$d/run-t12.cjs" q8-k42s96-eight-t12c q8-k42fs96-eight-t12c q8-k42fs96-eight-t12d q8-k42s96-eight-t12d
node "$d/check-t12.cjs" q8-k42s96-eight-t12c q8-k42fs96-eight-t12c q8-k42fs96-eight-t12d q8-k42s96-eight-t12d | Set-Content "$d/t12.json"
node "$d/t12-summary.cjs"
```

### 12 线程独立开关对照

[逐轮结果](t12.json)和[合并数据](t12-summary.json)。仍为 8 路总吞吐，每轮共 480 个首字后生成 token。四次复核与前两次扫描的输入、停止原因、输出序列、路由及 MTP 接受情况一致。

| 12 线程，8 路 | 解码两轮 | 合并 token/s | 含输入 token/s | 平均进程耗时 s | 首字中位数 s | 生成步间隔 P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| 关闭 | [23.14](q8-k42s96-eight-t12c.txt) / [24.83](q8-k42s96-eight-t12d.txt) | 23.95 | 10.65 | 56.63 | 6.77 / 5.98 | 642 / 611 |
| 开启 | [25.46](q8-k42fs96-eight-t12c.txt) / [25.56](q8-k42fs96-eight-t12d.txt) | 25.51 | 11.43 | 53.40 | 5.83 / 5.75 | 607 / 584 |

12 线程配对复核时，读完即算的解码提升 6.5%，进程平均节省 3.22 秒。专家计算区间从 22.90 降到 21.61 秒，主线程等待 GPU 从 0.85 降到 0.69 秒。开启时工作集峰值 16.48 GiB，整卡已用显存采样最高 6424 MiB。所有开启轮次连同扫描在内共计 1920 个解码 token，耗时 75.98 秒，合并 **25.27 token/s**，含输入 11.31，平均进程耗时 53.87 秒。四轮中三轮超过 25。

## 采用决定

保留为独立实验引擎可选能力，默认关闭。当前机器上，单路短题用 10 线程、关闭冷专家回调，8 路用 12 线程、打开回调，均固定每层 42 个 GPU 热点与 96 个 CPU 缓存槽。单路 32 题两轮合并 15.38，八路四轮合并 25.27，在本组短输出上达到 15 / 25。长回答尚未稳定达到 15，下一轮优先用新的长回答和长短混合请求复测，检查缓存抖动和尾延迟，避免将同题调参视为通用收益。没有更改纯 CPU 默认行为，没有验收来宾、服务取消、长上下文、运行时显存调整、外部同机排名或纯 GPU 路线。
