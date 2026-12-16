# 共同激活与 Gate/Up 重排实验

Windows CPU 研究工具。先按 [FFN 探测](../ffn-probe/README.md) 运行 0009，确保 output/ffn-study 已有原始 trace.bin、norms.bin、channels.csv 和 probe.exe。固定模型和 CPU AVX2 编译设置，实测使用 AVX512 VNNI 重排。只在 output 下生成引擎副本，正式源码及 GGUF 文件不写入。需要 Node、离线 Cargo 依赖、PowerShell 7 及可用磁盘空间。

## 同题复现

在仓库根执行，使用新的输出目录名。出现报错时停止，保留已产生的结果。同组版本共享一个已冻结的可执行文件，启动时传入不同实验模式。若要进行新的正式测试，省略 -SetPath，在冻结后生成新题。run.ps1 的 -Start 用于恢复从未启动的后续轮次。

```powershell
$run = 'ffn-cluster-repeat'
New-Item -ItemType Directory -Path "output/$run" -ErrorAction Stop
rustc -O --edition 2024 -C target-feature=+popcnt tools/ffn-cluster/fit.rs -o "output/$run/fit.exe"
Push-Location "output/$run"
./fit.exe ../ffn-study fit
Pop-Location
node tools/ffn-cluster/build.cjs $run
./tools/ffn-cluster/run.ps1 -Run $run -SetPath docs/benchmark/inference-sets/0010-c5f83ecb3f96b089.tsv
Push-Location "output/$run"
./fit.exe . evaluate > coverage.csv
Pop-Location
node tools/ffn-cluster/summary.cjs $run
node tools/ffn-cluster/report.cjs $run
```

新题首测才运行 `node tools/ffn-cluster/archive.cjs $run`。每个题集只允许建立一个对应归档，重测保留在各自的 output 目录。0010 的评估程序额外报告了分组覆盖率和未保留的局部贡献，训练逻辑未变。用重新生成的两份排列的 SHA-256 校验复现。

## 方法与限制

- 每层独立，通道分数为激活绝对值乘 Down 对应列范数。对 0009 的 1,133 个确认解码位置，收集每个通道进入前 973 名的位置集合。按平均局部平方占比分成 8 个等大频段，每个频段按贡献顺序取尚未分配的最高分通道，以 Jaccard 相似度选出 15 个近邻，合成一个 16 行 CPU 组。空集合之间相似度设为 1。最后按组的平均贡献和降序排列。hot.bin 仅按通道平均贡献排序，cluster.bin 为聚类排列，均按层连续保存小端 u16 原始行号。
- 固定保护第 0、6、35 层，其他层从低贡献端逐组删除。每层最多跳过一半通道，按 0009 上平均省略平方占比分别限制为 0.001% 和 2%。这些是探索配置，不是误差保证。按贡献排序对照和较大幅度配置采用相同逐层保留数。
- Gate 和 Up 权重按同一排列复制完整 Q4_K 行，再交给原有 SIMD 内核打包。只调度保留的行。将 SwiGLU 结果还原到原通道位置，剩余位置填零，然后用原始 Down 矩阵。full 重排所有层，跳算版本仅重排有裁减的层。所有输入和生成位置采用相同静态布局。不改 Down 的列、原始量化系数或线程池。
- base 为原始布局，full 为完整重排，safe 和 fast 分别为保守和较大幅度跳算，safe_mask、mask 先算完再在量化前置零相同通道，heat 为纯贡献排序后按 fast 的预算跳算。safe 只是内部模式名，不承诺无损。逐批验证实际调度的权重字节，并要求 base 与未改探针、full 逐题一致，两档跳算分别与掩码对照逐题一致，两轮重复的输出及停止原因完全相同。
- 日志 TRAFFIC 后依次为批号、Gate/Up、Down、注意力投影、输出头的打包矩阵字节。每次派发按被内核覆盖的块计一次，包含打包填充。同一块多次载入、缓存层级、预取、激活、KV、索引和重排开销不在该字节指标内。计时包括在线还原和调度，不含启动、预热、文件写入。内存峰值与进程总耗时包括装载和预热。
- coverage.csv 为未裁剪的新题解码位置回放。blocks16_top10 和 blocks256_top10 是前 973 个通道覆盖的块数均值，nonzero 列基于量化后非零的局部贡献。omitted 列是按各顺序跳过对应尾部时的平均局部贡献平方占比。256 通道统计为布局模拟，没改动实际 Down 权重。
