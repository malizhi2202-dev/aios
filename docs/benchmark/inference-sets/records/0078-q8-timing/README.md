# 0078 全 Q8 单路主模型耗时分解

**保留可选诊断，默认关闭。** 两次开启计时，线性注意力输入投影分别为 10.76、10.72 ms/token。注意力全部投影共 18.48 ms/token，超过冷读等待的 9.34 ms/token。若目标为每秒生成 20 token，每 token 的 72.55 ms 需要减少 22.55 ms。单项优化仍不足。预填充状态快照分别为 81.61、85.75 ms/请求，下一轮单独测试跳过已知提示词的回滚副本。

## 计时口径

旧 AIOS_PROFILE 将完整注意力与其投影合并，且主模型与草稿都经过相同的 attend。新开关 AIOS_LAB_CORE_STATS=1 只给主模型联合调度分配计时器。主模型每次前向按连续区间计时，按实际墙钟累计纳秒。首字前含首个生成步，后续单列。草稿不会写入主模型计时器。MoE、词表和生成草稿沿用原分段计时，首字前的草稿预填充没有独立计时，归入余项。

| 分项 | 首字前 ms/请求 | 生成 ms/token |
|---|---:|---:|
| PLE | 30.92 | 2.62 |
| 注意力前多分支混合 | 52.06 | 4.61 |
| 注意力结果注入及 FFN 前混合 | 43.17 | 3.69 |
| 线性注意力输入投影 | 111.90 | 10.74 |
| 线性注意力输出投影 | 38.52 | 3.77 |
| 卷积、归一化和状态准备 | 15.55 | 0.99 |
| 递归状态更新与门控 | 34.68 | 1.98 |
| 保存递归状态和卷积快照 | 83.68 | 1.58 |
| 全注意力 QKV 投影 | 28.71 | 2.71 |
| 全注意力和 KV 更新 | 6.04 | 0.51 |
| 全注意力输出投影 | 13.33 | 1.26 |
| 拒绝草稿后回滚 | 0 | 0.00058 |
| MoE 合计 | 538.52 | 30.46 |
| 词表头合计 | 2.93 | 2.63 |
| 已计时草稿 | 0.00058 | 4.90 |
| 其余时间 | 136.01 | 0.11 |
| 总计 | 1136.02 | 72.55 |

MoE 内含 CPU 命中计算 11.43、冷计算 2.22、共享稠密 3.05、冷读等待 9.34、热点等待 3.08 ms/token。热点等待是 CPU 等待 GPU 热点结果的时间。词表头含 DX12 predict 调用 2.51 ms/token，覆盖打包、提交、等待和结果归并，未单独测量 GPU 内核时间。以上嵌套项不再相加。[分项程序](core.cjs)和[原始分解](core.json)保留每题各阶段总和、未归类时间、分组、各轮和去除首题后的结果。计时两轮共 662 次首字后主模型前向、1,354 个验证位置，生成 1,202 个 token。每轮首字前 13,980 次线性层快照，生成 10,380 次。

## 计时开关对照

同一程序仅切换计时。每轮 32 题输入 26 至 47 token，19 号题 9 个输出后 EOS，其余到上限，共 633 个输出，扣除首字计 601 个。草稿提议 346 个，采纳 270 个。各轮输入、输出、停止原因、缓存命中和未命中、分深度提议与采纳完全一致。开启计时的两轮通过每题层数、提示长度、前向轮数、快照次数和计时不重复的核对。

| 顺序 | 生成 token/s | 16 上限 | 32 上限 |
|---|---:|---:|---:|
| [关 1](q8-k42s96-mixed-off1.txt) | 13.17 | 13.72 | 12.46 |
| [开 1](q8-k42ts96-mixed-core1.txt) | 13.66 | 14.31 | 12.84 |
| [开 2](q8-k42ts96-mixed-core2.txt) | 13.91 | 14.46 | 13.20 |
| [关 2](q8-k42s96-mixed-off2.txt) | 13.94 | 14.35 | 13.40 |
| 关合并 | 13.54 | 14.02 | 12.91 |
| 开合并 | 13.78 | 14.38 | 13.01 |

配对 +3.75% 和 −0.22%，合并 +1.78%。未改计算算法，方向不同，无法分离计时开销与整机波动，不能计作性能提升。关和开时的首字 P50 分别为 1.059、1.046 秒，P95 为 1.640、1.573 秒，生成步间隔 P95 为 219.47、209.70 ms，含输入吞吐 7.86、7.92，含启动 6.97、7.01 token/s。CPU 折算 16.47%、16.61%，整卡平均 8.00%、8.09%，进程峰值均约 15.68 GiB，整卡峰值 6424、6519 MiB。

原生测试 98 通过、6 忽略。第一轮[进程模块清单](modules-39532.csv)共 61 项，包含自研 aios_dx12.dll、D3D12 和 DXGI，采样未见 CUDA 或第三方推理引擎。[还原 0077 的补丁](restore-77.patch)在独立副本以 git -c core.autocrlf=false apply 验证，三份[原始摘要](restore-77.csv)一致。后续 0079 继续修改同三个文件，回放 0078 需先在副本中应用[0079 的逆补丁](../0079-q8-undo/restore-78.patch)。

## 设置和证据

2026-12-20，dev 9337812 工作区，Ryzen 9 8945HX，32 GB 内存，RTX 5070 Laptop 8 GB，Windows。只修改独立 aios-inference-lab 与构建脚本，原 CPU 路线保持 dc99050 冻结。全 Q8_0，单路 10 线程，公共前缀 16，分块预填充，FP32 KV，AVX-512 VNNI Q16，Q8 MTP 自动深度，D3D12 词表和每层 42 个热点专家，CPU 每层 96 槽原 LRU。关闭预加载、预读、映射、混合、轮询、读完回调、GPU 草稿、单冷专家分行、小批命中并行、分层容量及分阶段保护。CPU 负载按进程 CPU 秒除以 32 逻辑处理器和含启动墙钟折算。nvidia-smi 仅用于每 500 ms 采样整卡，保存于同名 CSV。

[构建](build.txt)、[测试](test.txt)、[源码和输入摘要](freeze.csv)、[运行器与全部参数](run.cjs)、[历史四题](smoke.txt)及[出题记录](generate.txt)。编译保留原有 submitted_tokens 未使用警告。历史四题对照 [0068](../0068-q8-cold/q8-v42fs96-quick-a.txt)核对输入、输出和停止原因。先冻结再用 node tools/New-InferenceSet.cjs timing78 生成[32 题](../../0078-timing78.tsv)。[实际题序](mixed.tsv)保持原序，归一化去重，24 题上限 16，8 题上限 32。ABBA 每轮重启进程，保留系统文件缓存。[逐题记录](round4.json)、[逐题检查](check.cjs)、[汇总程序](summary.cjs)、[运行汇总](summary.json)。只测单路短输出，未测试并发、长答、隔离工作区、其他精度、来宾或外部排名。

复跑时将本目录 cjs 复制到同级空目录，使用已归档的原题并调整下方目录变量。原始日志拒绝覆盖。核对存量证据可在原目录直接运行 summary.cjs 和 core.cjs，省略重定向。

```powershell
$d='docs/benchmark/inference-sets/records/0078-q8-timing'
.\tools\Build-Qwen4Dx.cmd timing
if ($LASTEXITCODE) { throw 'build failed' }
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --manifest-path aios-inference-lab/Cargo.toml --target-dir output/35-lab-timing --release --offline --locked
if ($LASTEXITCODE) { throw 'tests failed' }
node "$d/smoke.cjs"
if ($LASTEXITCODE) { throw 'smoke failed' }
node "$d/suite.cjs"
if ($LASTEXITCODE) { throw 'suite failed' }
node "$d/summary.cjs" > "$d/summary.json"
node "$d/core.cjs" > "$d/core.json"
```
