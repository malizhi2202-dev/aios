# 0066 全 Q8 热点专家与 CPU/GPU 重叠计算

基于 0064/0065 的独立实验引擎，原 CPU 源码保持冻结。比较同题纯 CPU、仅 GPU 词表、GPU 词表与静态热点专家并行、CPU 缓存扩容。先用独立 0063 题校准专家使用次数，固定映射，再生成新题测试。

## 对照与原理

- 机器为 Windows x64，Ryzen 9 8945HX，32 GiB DDR5-5200，RTX 5070 Laptop 8 GB。Qwen4-35B-A3B 全 Q8_0，联合解码，8 个 CPU 工作线程，单路，VNNI Q16，FP32 KV，Q8 MTP 动态深度。显式关闭局部 Q4、残差补偿、专家映射、预加载和旧 GPU 输出层。问答入口与分词器沿用原版。原 aios-inference 代码不动。
- 用 [0063 的 32 题](../0063-lab-q8/short.tsv) 单独校准。统计每层每个路由专家在预填充及验证中的使用次数，保存 [40 × 256 计数](routes.tsv)，文件 SHA-256 为 b6e265b463bc1cf73c26dc7a44e4575a4f87e52f9efe14201019fbbf796813de。每层按次数降序、同分时按 ID 升序入选。校准只收集路由统计，未用新题拟合。校准输出与 [0063 历史结果一致](calibration.json)。[校准集占比](coverage.json)中前 24 和前 36 分别约 50.0%、60.8%，不能直接代表新题。
- 生成器 `node tools/New-InferenceSet.cjs hot66` 遇到[教学中等题耗尽](generate.txt)。补充五个场景，只在历史候选耗尽时使用，原种子[成功生成](generate2.txt)。[原题](../../0066-hot66.tsv)与[固定上限 16 的 32 题](short.tsv)分开保存。前四题用于开关筛选，计入整组统计，不作独立留出集。另用 [0062 两题](../0062-cpu-transfer/reply.tsv) 各最多 128 和 [0050 一题](../0050-accept/long.tsv) 最多 256，旧题结果单列。
- [GPU 工作线程](../../../../../aios-inference-lab/src/host/qwen4/dx12/hot.rs)专用 D3D12 队列，每个热点专家的 gate/up 和 down 直接保留原 Q8 权重和尺度。GPU 做两个矩阵投影，中间 SiLU 与重新量化由该线程在 CPU 完成。主线程并行执行共享计算和其余专家的读取、计算，在[合并前](../../../../../aios-inference-lab/src/host/qwen4/model/schedule.rs)等 GPU，按原路由顺序加权。每层只保留一批在途工作，队列只传自有数据。按显存放置属于混合推理，未实现纯 GPU 或在线替换。
- `hot_busy_ms` 是 GPU 工作线程两次调度、传输、中间计算和等待总时长，不能当作 GPU 内核时长。`hot_wait_ms` 是主线程取结果时的等待，与 GPU 工作线程时间有重叠。专家文件读取的 `wait_ms` 单独记录。生成速度按首 token 之后的总 token 数除以总解码时间。含输入吞吐不含进程初始化，另列从 Node 启动到退出墙钟。每次只启一个被测进程，Windows 文件缓存未清空。
- [首版构建](build1.txt)、[冻结摘要](freeze.csv)、[程序和自研 DLL 导入表](dependents.txt)。[四题逐位验证](quick.json)中每层 24 个专家时，核对 24,563 个路由向量共 75,457,536 个专家投影标量，另验 18,624,000 个词表分数，未发现差异。同步复算多次读盘，1.99 token/s 不纳入排名。[四题初筛](screen.json)CPU 9.81，仅 GPU 词表 10.27，词表加每层 24、36 个专家分别 11.14、12.17。36 个专家占权重缓冲 4860 MiB，另有 GPU 词表和队列资源，整卡一次[采样](k36-gpu.csv)6044 MiB。
- [112 个 CPU 缓存槽尝试](q8-bs112-quick.txt)启动前自检可用 19539 MiB，保留模型和系统所需 7 GiB 后估算上限为 96 个槽，进程按保护条件退出。未使用该次速度。首版中断后改测显存侧热专家，未启动原队列中的三个后续扩容项。

## 首版结果

[逐轮及合并指标](summary.json)和[按题配对](paired.json)。CPU 与每层 36 个热点专家的单路主对照采用正反两轮，穿插一轮仅词表的诊断。按总生成 token 除以总解码时间合并。各条件的输入、停止原因和输出逐 token 一致。不同题组分别计分。

| 32 题 × 16 | 解码 token/s | 含输入 token/s | 平均读等待 s | 平均进程耗时 s |
|---|---:|---:|---:|---:|
| [CPU 首轮](q8-b-short-a.txt)、[反向](q8-b-short-b.txt) | 10.97 | 5.48 | 26.32 | 95.45 |
| [仅 GPU 词表](q8-h-short-a.txt)，一次 | 10.25 | 5.25 | 26.97 | 101.71 |
| [GPU 词表＋每层 36 个专家](q8-k36-short-a.txt)、[反向](q8-k36-short-b.txt) | 13.47 | 7.11 | 16.69 | 81.88 |

相对 CPU 解码提升 22.8%，64 个配对有 63 个更快，平均首字 1.55 → 1.14 秒。每轮 371520 次路由中 GPU 分担 222342 次，约 59.85%。专家缓存未命中 43336 → 24368。GPU 工作线程平均忙 14.15 秒，主线程等结果 2.22 秒。逐轮对照支持计算和读权重重叠有效，无法由此推断 PCIe 或显存带宽已饱和。

[两题最多 128](reply.json)解码 11.15 → 13.66，进程实际耗时 25.46 → 28.12 秒。[固定 256](long.json)解码 10.73 → 14.44，含输入 8.63 → 11.59，进程实际耗时 31.25 → 32.52 秒。两项均只有一次，长回答的生成节省尚未抵消新进程上传成本。原始日志均按标签命名。

## 第二版结果

[构建](build2.txt)、[程序、权重清单与分词入口摘要](freeze2.csv)、[导入表](dependents2.txt)、[反向长题 PID 35872 已加载模块](q8-k42s96-long-r2b-modules.txt)。本轮独立编译的 Rust、C++、HLSL 通过 D3D12 调度。沙箱内无法枚举其他被测进程，按日志中的 PID 单独读取模块，见自研 aios_dx12.dll、D3D12 和系统驱动，未发现 CUDA、cuDNN、cuBLAS、TensorRT、ONNX Runtime 或 PyTorch。该清单是一次运行时抽样。

将每层上限从 36 增至 42 个专家。加载前按 DXGI 本地可用预算检查，保留 128 MiB。两个设备上下文在固定权重传完后释放各 288 MiB 的上传区。42 × 40 个专家共 5670 MiB，词表 545.625 MiB，另有设备和队列资源。[整卡单点](k42-gpu.csv)为 6278 MiB。实际空闲显存小于门槛时会终止初始化，尚无运行中自动换出。

[四题复算](q8-v42s96-quick-r2b.txt)的 31067 个路由向量、95437824 个投影标量及 18624000 个词表分数逐位一致。[四题筛选](screen2.json)在 8 线程下 CPU 96 槽 9.71，热点 42 配 88 槽 12.01、96 槽 12.53。96 槽另开 CPU 预读 1 个冷专家，605 次预读 379 次有效，读等待 2.26 → 1.94 秒，解码降到 11.97。长题也降至 12.11，读等待 3.28 → 5.79 秒。预读未采用。长题 88 槽单次 11.10，波次间隔 P95 为 311 ms，不能单凭这一次归因于槽位数量。

[逐轮结果](summary2.json)与[按题对照](paired2.json)。同版 8 线程、96 槽，解码速度按总量合并。两轮顺序为 CPU→混合和混合→CPU，长题首轮后另有预读与容量诊断。耗时列为两次平均，含输入吞吐含预填充、排除模型启动，进程耗时另含加载和退出。

| 单路 | 两次解码 token/s | 合并 token/s | 含输入 token/s | 读等待 s | 加载 s | 进程耗时 s |
|---|---:|---:|---:|---:|---:|---:|
| 32 × 16 CPU | [11.70](q8-bs96-short-r2a.txt) / [10.86](q8-bs96-short-r2b.txt) | 11.26 | 5.78 | 22.23 | 0.76 | 90.60 |
| 32 × 16 热点混合 | [14.36](q8-k42s96-short-r2a.txt) / [13.10](q8-k42s96-short-r2b.txt) | 13.70 | 7.44 | 13.52 | 8.78 | 79.72 |
| 1 × 256 CPU | [11.77](q8-bs96-long-r2a.txt) / [11.78](q8-bs96-long-r2b.txt) | 11.78 | 9.29 | 4.52 | 0.75 | 29.04 |
| 1 × 256 热点混合 | [14.52](q8-k42s96-long-r2a.txt) / [14.00](q8-k42s96-long-r2b.txt) | 14.26 | 11.29 | 3.33 | 9.91 | 34.32 |

- 短题解码提升 21.7%，64 次请求配对中 59 次更快，平均首字 1.44 → 1.06 秒，首字不含加载。两次各自去除首题后合并为 11.37 → 13.85。每轮 GPU 分担 237707 / 371520 次路由，缓存未命中 38716 → 19634。主线程平均等 GPU 2.35 秒。波次间隔 P95 分别为 CPU 268 / 283 ms、混合 209 / 226 ms，MTP 可一次生成多个 token。进程峰值工作集最高 15.55 → 15.66 GiB。
- 长题生成完整 256 个 token，按首字后 255 个计速，合并提升 21.1%。两轮波次间隔 P95 分别为 CPU 193 / 185 ms、混合 162 / 173 ms。CPU 与混合的 MTP 尝试 115、接受 85 一致。每次从头启动仅答一题时混合多用 5.28 秒，32 题共用进程则节省 10.88 秒。适合多请求摊销初始化。两种负载均未稳定达到 15。

## 第二版并发

每组 32 题，按原顺序每次组成 2 / 4 / 8 个请求，每条恰好生成 16 个 token。按每波首字后的总生成量除以各波解码时间之和。8 线程、96 槽、每层 42 个热点。每档各一轮，2 路和 8 路先 CPU，4 路先混合。各宽度内输入、token、停止完全一致。CPU 单轮低于 [0064 不同题集的历史](../0064-dx-q8/README.md)，新题、内存压力与缓存条件均可能影响结果。不能将下表差距外推成稳定增幅。

| 并发 | CPU → 混合总解码 token/s | 含输入 token/s | 首字中位 s | 波次间隔 P95 ms | 读等待 s | 进程耗时 s |
|---|---:|---:|---:|---:|---:|---:|
| [2](two.json) | 8.39 → 16.67 | 4.05 → 8.59 | 4.44 → 1.80 | 795 → 258 | 33.72 → 12.10 | 128.45 → 68.60 |
| [4](four.json) | 10.19 → 21.42 | 4.47 → 9.87 | 7.60 → 3.22 | 996 → 359 | 32.22 → 10.93 | 116.31 → 61.20 |
| [8](eight.json) | 10.21 → 20.19 | 4.82 → 9.80 | 14.11 → 6.77 | 1821 → 854 | 28.02 → 12.90 | 108.14 → 61.67 |

随 [run.cjs](run.cjs) 以约 500 ms 间隔记录 nvidia-smi，文件为同名 CSV，列顺序为时间、整卡利用率 %、已用显存 MiB、功率 W、温度 °C。这个监控工具不参与计算。2 / 4 / 8 路混合进程峰值工作集 15.96 / 16.34 / 16.57 GiB。整卡已用显存采样最高 6282 / 6377 / 6278 MiB，含启动阶段的利用率采样均值为 7.39 / 7.24 / 5.99%。数据包含其他系统活动，采样可能错过短峰值，个别启停瞬间功率异常，不据此判断能效。CPU 进程累计秒数除以启动至退出秒数分别约 4.34 / 4.32 / 4.35 核，计时点不同，仅作粗估。GPU 的中间张量仍需回读和二次提交，后续优先检查 4 路冷专家等待、每层两次提交以及运行时显存余量。未达 25，未验证纯 GPU、长上下文或全球排名。

## 线程数与数值一致性

[第二版 256 上限首次差异](threads-first.json)与[监控汇总](threads.json)。同一混合配置改变工作线程，8 线程两次合并 14.26。16 线程 12.98，输出一致。6 / 10 / 12 线程分别 13.92 / 13.98 / 13.73，均从输出的第 143 个 token 开始由 95948 变为 101732，MTP 从 115 次尝试、85 次接受变为 122 / 86。保留首轮差异及失败退出码语义，不能作为相同输出排名。

补测第二版纯 CPU 时，[6](match6.json)、[10](match10.json)、[12](match12.json)、[16](match16.json) 线程各自与相同线程数的混合版输出一致。对应纯 CPU 分别为 6.67 / 7.12 / 7.56 / 10.89，启动时间和系统负载不同，仅作正确性诊断。6、10、12 线程的 CPU 对照也复现了同一个分歧点。

[旧门控最小测试](gate-before.rs)将混合门控的一次处理拆成大小不同的块。完整的 16 元素块用 AVX-512 多项式近似 sigmoid，尾块用标量 exp。线程不同导致分块边界改变，部分值的计算路径随之变化。[失败日志](gate-before.txt)记录到 3012605857 与 3012605858 的位型差异。第三版只在独立实验程序里将尾部改成 AVX-512 掩码加载与写回，和整块执行相同的运算。非 AVX-512 逻辑保留。[修正后最小测试](gate-after.rs)在分块大小 1 到 33 以及 128 / 171 / 205 / 256 / 342 下[逐位通过](gate-after.txt)。同一检查加入 Rust 测试。

第二版 [cargo check](portable.txt) 与 [native 测试](native.txt)通过，87 通过、6 忽略。该次 check 继承 native 编译参数。复用 0065 的四题和同精度 CPU 记录，[混合精度](mix-hv-quick.txt)及[全 Q4 末 10 层专家](q4-ev-quick.txt)分别复算 20113920 和 52277760 个标量，输入、输出、停止原因一致。这两组只测接口和计算回归，不能推出跨精度质量相同。

## 第三版回归

[构建](build3.txt) · [源码及输入摘要](source3.sha256) · [程序、模型清单及分词入口摘要](freeze3.csv) · [导入表](dependents3.txt) · [进程模块](q8-k42s96-short-r3a-modules.txt) · [普通检查](portable3.txt) · [原生测试](native3.txt)。PID 17944 的 61 个模块中见本地 aios_dx12.dll、系统 D3D12、DXGI 和驱动，未检出 CUDA 或第三方推理库。普通构建检查通过，有未使用 Mutex 导入警告。原生 release 测试 88 通过、6 忽略，有 submitted_tokens 未使用警告。运行环境仅 Windows 宿主机，未测试来宾或发布版本。

8 线程、96 槽、每层 42 个热点，单次先测混合后测 CPU。[32 题短输出](short3.json) CPU 10.78 → 混合 13.51，含输入 5.51 → 7.30，总耗时 94.95 → 80.29 秒。[单题 256](long3.json) CPU 12.20 → 混合 13.90，含输入 9.66 → 11.12，总耗时 28.12 → 32.70 秒。同版两种负载均逐 token 一致。该轮只做修正后的复核，未和第二版的正反轮合并。多路性能数据来自第二版。

[最终逐 token 对照](final.json)以第二版 8 线程 CPU 为参照，第三版 6 / 8 / 10 / 12 / 16 线程混合输出均与参照 256 个 token 和停止原因一致，原第 143 个 token 差异消失。第三版的 8 和 10 线程 CPU 也与参照一致。混合 6 / 8 / 12 / 16 线程分别为 14.28 / 13.90 / 14.30 / 13.48，各一次。10 线程[首轮](q8-k42s96-long-r3t10a.txt) 14.84，[复测](q8-k42s96-long-r3t10b.txt) 14.80，合并 510 个解码 token 为 **14.82 token/s**，两轮进程耗时 30.72 和 30.62 秒。10 线程 CPU 单次 7.02，读等待 6.89 秒，同轮 8 线程 CPU 为 12.20。10 线程结果只作为固定长回答的候选，不能拿明显偏低的 CPU 单次值作普遍提速比例。未达 15，未测 10 线程短题和多路。修改后再次逐位复算 [Q8＋局部 Q4](mix-hv-quick-r3.txt) 和 [全 Q4](q4-ev-quick-r3.txt)，四题均与 0065 同精度 CPU 输入、输出和停止原因一致。

## 复现步骤

均从仓库根运行，使用本机已转换的 Q8_0 主权重和 Q8 MTP。源码来自 dev 9337812 的工作区，独立引擎从 dc99050 的 Git 对象提取共享模块。命令中的每个标签均有同名原始 txt，首行为参数和实际环境，末行记录退出码与计时。输出独占创建，复跑应在单独副本中使用新标签，勿覆盖原日志。保留已有的 routes.tsv 时跳过校准标签。若从头校准，仅在没有 routes.tsv 的新目录运行 q8-b-train。新版采用 [run.cjs](run.cjs)，[check.cjs](check.cjs) 核对真实配置、输入、输出、停止和调用计数，发现 token 差异以非零状态退出。

- 使用当前代码重建第三版。需要回放历史时，在不同副本中分别用 `git apply --ignore-space-change` 应用 [首版还原补丁](replay-66a.patch) 或 [第二版还原补丁](replay-66b.patch)，再按下方对应版本构建。补丁相对当前实验源码，不能叠加。[0065 还原补丁](replay-65.patch)仅回退本轮实验引擎源码，构建脚本保留新输出目录选择。hot / hot2 / hot3 只指定输出路径，不能代替切换代码。
- b 为 CPU，h 为仅 GPU 词表，kN 为 GPU 词表与每层 N 个专家，vN 打开复算，p 预读 1 个冷专家。sN 为每层 CPU 缓存槽，缺省 88。r2 / r3 分别选第二版和第三版程序，tN 改 CPU 工作线程数，未指定时为 8。所有运行串行执行。兼容性复测用 [abi.cjs](abi.cjs) 和 0065 的同格式 CPU 记录。

```powershell
$d='docs/benchmark/inference-sets/records/0066-q8-hot'
# 首版
.\tools\Build-Qwen4Dx.cmd hot
node "$d/run.cjs" q8-b-train q8-b-quick q8-v24-quick q8-k24-quick q8-h-quick
node "$d/run.cjs" q8-bs112-quick
# 上一条为触发保护的诊断，以下另起一组
node "$d/run.cjs" q8-k36-quick q8-b-short-a q8-k36-short-a q8-h-short-a
node "$d/run.cjs" q8-k36-reply-a q8-b-reply-a q8-b-long-a q8-k36-long-a q8-k36-short-b q8-b-short-b
node "$d/summary.cjs"
node "$d/../0063-lab-q8/paired.cjs" "$d/short.tsv" "$d/q8-b-short-a.txt" "$d/q8-k36-short-a.txt" "$d/q8-b-short-b.txt" "$d/q8-k36-short-b.txt"

# 第二版
.\tools\Build-Qwen4Dx.cmd hot2
node "$d/run.cjs" q8-k42-quick-r2 q8-k42s96-quick-r2 q8-k42ps96-quick-r2 q8-bs96-quick-r2
node "$d/run.cjs" q8-bs96-long-r2a q8-k42s96-long-r2a q8-k42ps96-long-r2a q8-k42-long-r2a q8-bs96-short-r2a q8-k42s96-short-r2a
node "$d/run.cjs" q8-k42s96-short-r2b q8-bs96-short-r2b q8-k42s96-long-r2b q8-bs96-long-r2b q8-v42s96-quick-r2b
node "$d/summary2.cjs"
node "$d/../0063-lab-q8/paired.cjs" "$d/short.tsv" "$d/q8-bs96-short-r2a.txt" "$d/q8-k42s96-short-r2a.txt" "$d/q8-bs96-short-r2b.txt" "$d/q8-k42s96-short-r2b.txt"
node "$d/run.cjs" q8-k42s96-long-r2t12a q8-k42s96-long-r2t16a q8-k42s96-long-r2t10a q8-k42s96-long-r2t6a
node "$d/run.cjs" q8-bs96-two-r2a q8-k42s96-two-r2a q8-k42s96-four-r2a q8-bs96-four-r2a q8-bs96-eight-r2a q8-k42s96-eight-r2a
node "$d/sweep.cjs" two four eight
node "$d/abi.cjs" mix-hv-quick q4-ev-quick
node "$d/run.cjs" q8-bs96-long-r2t6a q8-bs96-long-r2t10a q8-bs96-long-r2t12a q8-bs96-long-r2t16a
node "$d/sweep.cjs" match6 match10 match12 match16
node "$d/sweep.cjs" threads
# 上条保留跨线程的原始失败。下面的 before 也应失败
foreach ($when in 'before','after') {
    rustc --edition=2024 --test -C target-cpu=native -O "$d/gate-$when.rs" -o "output/gate-$when.exe"
    & "output/gate-$when.exe"
}

# 第三版
.\tools\Build-Qwen4Dx.cmd hot3
$env:RUSTFLAGS=$null
node aios-inference-lab/prepare.cjs
cargo check --manifest-path aios-inference-lab/Cargo.toml --offline --locked --target-dir output/35-lab-portable
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --manifest-path aios-inference-lab/Cargo.toml --target-dir output/35-lab-hot3 --release --offline --locked
node "$d/run.cjs" q8-k42s96-long-r3t12a q8-k42s96-long-r3t10a q8-k42s96-long-r3t6a q8-k42s96-long-r3a q8-k42s96-short-r3a
node "$d/run.cjs" q8-bs96-short-r3a q8-bs96-long-r3a q8-k42s96-long-r3t16a q8-bs96-long-r3t10a q8-k42s96-long-r3t10b
node "$d/abi.cjs" mix-hv-quick-r3 q4-ev-quick-r3
node "$d/final.cjs"
```
