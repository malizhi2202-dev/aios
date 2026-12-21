# 0075 全 Q8 小批次命中专家并行

**不采用，保持关闭。** 0074 原方式每生成 token 在命中计算上花费 12.01 ms。本轮单独测试命中任务少时将同一专家 gate 和 up 投影交给两个线程，后完成的一方继续 down 投影。原冷读调度、GPU 热点和权重不动。预计加速计算可能增大取回冷读的等待，故同时核对两者合计和总速度。

单路 10 线程，96 槽，42 热点。先四题逐位对照，后独立 32 题按 ABBA 复测。要求所有输出与停止原因一致，正反解码均提升，才考虑扩大验证。默认关闭。命令为 tools/Build-Qwen4Dx.cmd hits、native cargo test、node 本目录/smoke.cjs、node tools/New-InferenceSet.cjs hits75、node 本目录/suite.cjs。

## 结果

[四轮逐题记录](round4.json)和[汇总](summary.json)。全部触及上限，每轮输出 640 个 token，去首字后计 608 个。按总生成量除以总解码秒数。各轮输入与输出 token、停止原因、MTP 各深度提议及采纳数、专家命中与未命中数一致。每轮有 15,991 个符合条件的命中专家任务，涉及 18,725 个向量，开启时全部处理，首字前无触发。

| 单路 | 合计 token/s | 16 上限 | 32 上限 | 小批次命中 ms/token | 命中计算与冷读等待合计 ms/token |
|---|---:|---:|---:|---:|---:|
| [原方式 1](q8-k42s96-mixed-off1.txt) | 13.88 | 14.40 | 13.20 | 4.010 | 22.08 |
| [并行 1](q8-k42ts96-mixed-pair1.txt) | 13.55 | 13.84 | 13.15 | 3.130 | 22.68 |
| [并行 2](q8-k42ts96-mixed-pair2.txt) | 13.19 | 13.55 | 12.69 | 3.157 | 21.88 |
| [原方式 2](q8-k42s96-mixed-off2.txt) | 13.77 | 14.15 | 13.25 | 4.053 | 22.42 |

合并 13.83→13.37（−3.34%），正向 −2.43%，反向 −4.22%。16 上限 14.28→13.69，32 上限 13.22→12.92。小批次耗时下降 22.04%，命中计算由 11.87 降到 10.97 ms/token，冷读等待由 10.38 升到 11.31，合计 22.25→22.28。GPU 热点等待 2.91→3.66，MoE 合计 31.59→32.61。计时重叠，局部收益未转化为总提速。只有在能改善读取与计算重叠后才建议重试。

| 观测 | 原方式 | 并行 |
|---|---:|---:|
| 含输入 / 含启动 token/s | 7.99 / 7.04 | 7.75 / 6.90 |
| 首字 P50 / P95 秒 | 1.038 / 2.001 | 1.094 / 1.997 |
| 生成步 P95 ms | 222.16 | 235.52 |
| CPU 秒 / 每轮墙钟秒 | 481.67 / 90.87 | 484.46 / 92.80 |
| 进程 CPU 折算 / 整卡利用率 | 16.56% / 8.00% | 16.31% / 7.75% |
| 峰值内存 GiB / 整卡显存 MiB | 15.68 / 6519 | 15.68 / 6377 |

CPU 按 32 逻辑处理器和启动至退出时间折算，GPU 为同名 CSV 中 500 ms 采样的有效读数均值。MTP 每步可生成多个 token。未测长输出、并发、工作区隔离、其他精度或来宾。同精度一致性不能代替质量验收。

## 实现与等价核对

2026-12-20，dev 9337812 工作区，独立引擎，沿用冻结的 CPU 基线 dc99050。Ryzen 9 8945HX、32 GB、RTX 5070 Laptop 8 GB，Windows。仅在全 Q8、GPU 热点、首字后、没有冷读回调的缓冲读取路径使用。所有命中专家均只处理 1 至 8 个位置，且两倍任务数不超过解码线程上限时才可拆分。每个线程负责 gate 或 up 的整块投影，先完成的一方把结果放在 OnceLock，另一方按原顺序计算 SiLU(gate) × up，再做 down。原有路由顺序与冷读派发不动。

- [构建](build.txt)、[测试](test.txt)使用 native release，95 通过，6 忽略。新增线程不足与两种完成顺序测试。原有 submitted_tokens 未使用警告。[静态依赖](dependents.txt)与[首轮候选 61 个动态模块采样](modules-14388.csv)未见 CUDA 或第三方推理引擎，运行路径包括自研 aios_dx12.dll、D3D12、DXGI。nvidia-smi 仅采样。
- [冻结摘要](freeze.csv)含程序、源码、模型清单、分词器和脚本。需要复原 0074 时可在独立副本使用[补丁](restore-74.patch)并核对[原文件摘要](restore-74.csv)。
- [历史四题逐位复算](q8-k42ts96-quick-verify.txt)使用 AIOS_LAB_PAIR_HITS=verify，逐向量校验 522、635、408、587 次，共 2,152 个 2,048 维向量，4,407,296 个 FP32 值逐位一致。[输入、64 个输出 token 与停止原因](smoke.txt)和[0068 四题](../0068-q8-cold/q8-v42fs96-quick-a.txt)匹配。复算不计入测速。
- 先冻结程序再按种子 hits75 [出题](generate.txt)。[原题](../../0075-hits75.tsv)经去重，按[实际输入](mixed.tsv)原序单路运行，26 至 52 个输入 token，长输入组 8 题上限 32，其他 24 题上限 16。测速使用同一个程序，四次独立启动，保留系统文件缓存。两侧均开分段统计，AIOS_LAB_PAIR_HITS 依次为 0、1、1、0。
- 全 Q8_0、FP32 KV、Q16 VNNI、Q8 MTP 自动深度、分块预填充、公共头 16、DX12 主词表及热点。关闭数值复算、GPU 草稿、冷读回调、冷读单任务按行并行、预读、预加载、映射、轮询和混合精度。[实际参数](run.cjs)另存于每次日志首行。

## 复现

原目录可单独用最后一条命令复算。复测沿用已存原题，将五份 cjs 放在同层空目录并修改目录名，避免覆盖原始输出。

```powershell
$d='docs/benchmark/inference-sets/records/0075-q8-hits'
.\tools\Build-Qwen4Dx.cmd hits
if ($LASTEXITCODE) { throw 'build failed' }
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --manifest-path aios-inference-lab/Cargo.toml --target-dir output/35-lab-hits --release --offline --locked
if ($LASTEXITCODE) { throw 'test failed' }
node "$d/smoke.cjs"
if ($LASTEXITCODE) { throw 'verification failed' }
node "$d/suite.cjs"
if ($LASTEXITCODE) { throw 'suite failed' }
node "$d/summary.cjs"
```
