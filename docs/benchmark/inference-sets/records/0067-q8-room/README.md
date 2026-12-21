# 0067 全 Q8 启动时按显存预算选择热点专家

接续 [0066](../0066-q8-hot/README.md)。原 CPU 路线冻结。dev 9337812 工作区，Windows、Ryzen 9 8945HX、32 GB DDR5-5200、RTX 5070 Laptop 8 GB。自研 DirectX 12。

比较同一独立实验程序的固定 42 与 auto。每层增加一个专家总成本为 135 MiB，预算上限 45，保留 128 MiB。预期部分冷读取和 CPU 计算转到 GPU，可能增加上传耗时和显存压力。先逐位复算后对照，保留负结果。命令为 tools/Build-Qwen4Dx.cmd room，node tools/New-InferenceSet.cjs room67 和本目录 run.cjs。历史 256 输出单列，新题短输出和并发另列。

## 方法与证据

[实验源码](../../../../../aios-inference-lab/src/host/qwen4/dx12/hot.rs)在词表和两个 D3D12 上下文建立后、上传专家前查询 DXGI 本地显存预算减当前用量。显式设 `AIOS_LAB_HOT_K=auto` 时，容量为剩余 MiB 扣除 128 后除以 135 向下取整，上限 45。预算不足一个槽时终止。固定整数仍要求精确装入，未设置且启用档案时仍取 24。不开热点档案则不会创建专家工作线程。容量只在启动时计算，运行时不切换，不改变路由算法、量化精度或输出聚合顺序。

- [旧版源码](hot-before.rs)、[旧构建脚本](build-before.cmd.txt)、[向 0066 第三版还原的补丁](restore-66.patch)。仅在独立副本执行 `git apply --ignore-space-change`，再使用 0066 对应补丁回放更早版本。room / hot3 只选择构建目录。
- [构建日志](build.txt)、[程序与权重清单摘要](freeze.csv)、[源码和输入摘要](source.sha256)、[程序和 DLL 导入表](dependents.txt)、[PID 9600 的 61 个加载模块](q8-vAs96-quick-a-modules.txt)。使用本地 aios_dx12.dll、D3D12、DXGI 与驱动，未查到 CUDA、cuDNN、cuBLAS、TensorRT、ONNX Runtime 或 PyTorch。原始纯 CPU 工程未参与编译，共享源码由 prepare.cjs 只读提取 dc99050 的对应模块。
- [普通检查](portable3.txt)通过，保留未使用 Mutex 导入警告。[原生 release 测试](native3.txt) 89 通过、6 忽略，保留 submitted_tokens 未使用警告。新增容量边界测试覆盖可用显存刚好达标、差一个字节、极低预算、无效参数和自动容量上限。
- 使用 [0063 的独立校准档案](../0066-q8-hot/routes.tsv)。[新题](../../0067-room67.tsv)在构建后用种子 room67 [生成](generate.txt)。只将第 4 列上限改为 16，保留原顺序、工作区编号、题型、场景和题面，得到 [32 题](short.tsv)，取前四条为 [核验集](quick.tsv)。长题沿用 [0050](../0050-accept/long.tsv) 的单次 256 输出。实际输入和停止原因记录在同名 txt，首行记录清理 AIOS 环境后设置的开关，末行为退出码与进程耗时。Windows 文件缓存未强制清空，每次只运行一个被测推理进程。
- Qwen4-35B-A3B 全 Q8_0，VNNI Q16，FP32 KV，联合自动深度 Q8 MTP，按块预填充。CPU 缓存 96 槽，单路 10 线程，4 路 8 线程。长题公共头 0，其余为 16。局部 Q4、补偿、映射、预读、预加载、向量选词、旧 GPU 输出层均关闭。新 GPU 词表和热点只在非 CPU 对照中开启。两种容量均使用同一实验二进制。自动策略本轮均选 45。
- [四题 CPU](q8-bs96-quick-a.txt)及[同步复算](q8-vAs96-quick-a.txt)逐 token 一致。[核验详情](quick.json)中核对 30696 个向量、94298112 个专家投影标量、18375680 个词表分数，无逐位差异。同步复算性能不列入速度对照。
- [汇总](summary.json)中解码按首字后 token 总数除以解码秒数总和，含输入吞吐按输出总数除以包含预填充的推理时间，另列整个进程平均墙钟。首字是进程加载后的请求延迟。P95 指每波生成步间隔，MTP 一步可能有多个 token。CPU 核数按进程累计 CPU 秒 / 墙钟近似。每次由 nvidia-smi 以约 500 ms 间隔记录同名 CSV，列为时间、整卡利用率 %、显存 MiB、功率 W、温度 °C，仅作监控，不参与计算。含启动及其他进程，采样可能漏掉峰值，启停瞬间功率异常，未据此判断能效。

## 复现命令

在仓库根目录 PowerShell 执行。生成器只在新题尚未归档时使用一次 `node tools/New-InferenceSet.cjs room67`，已归档时直接用 [short.tsv](short.tsv)、[quick.tsv](quick.tsv)。[运行器](run.cjs)按参数串行运行，每个日志独占创建。回放请用独立记录目录副本并保留相邻校准目录，或用未占用的尾缀并同步更新 [汇总脚本](summary.cjs) 的标签。b 表示 CPU，k42 和 kA 为固定 42 与 auto，vA 表示 auto 加 CPU 复算。s96 是 CPU 每层的缓存槽数。a 和 b 后缀标明轮次。

```powershell
$d='docs/benchmark/inference-sets/records/0067-q8-room'
.\tools\Build-Qwen4Dx.cmd room
if ($LASTEXITCODE) { throw 'Build failed' }
$env:RUSTFLAGS=$null
node aios-inference-lab/prepare.cjs
cargo check --manifest-path aios-inference-lab/Cargo.toml --offline --locked --target-dir output/35-lab-portable
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --manifest-path aios-inference-lab/Cargo.toml --target-dir output/35-lab-room --release --offline --locked
node "$d/run.cjs" q8-bs96-quick-a q8-vAs96-quick-a
node "$d/check.cjs" q8-bs96-quick-a q8-vAs96-quick-a
node "$d/run.cjs" q8-k42s96-long-a q8-kAs96-long-a q8-kAs96-long-b q8-k42s96-long-b
node "$d/check.cjs" q8-k42s96-long-a q8-kAs96-long-a q8-kAs96-long-b q8-k42s96-long-b
node "$d/run.cjs" q8-kAs96-four-a q8-k42s96-four-a q8-k42s96-four-b q8-kAs96-four-b
node "$d/check.cjs" q8-kAs96-four-a q8-k42s96-four-a q8-k42s96-four-b q8-kAs96-four-b
node "$d/run.cjs" q8-k42s96-short-a q8-kAs96-short-a q8-kAs96-short-b q8-k42s96-short-b
node "$d/check.cjs" q8-k42s96-short-a q8-kAs96-short-a q8-kAs96-short-b q8-k42s96-short-b
node "$d/summary.cjs"
```

## 结果与适用范围

[四路原始对照](four.json)中第 8 条提示词为 “Write a tagline for a sports day.”，四轮都正常输出 9 个 token，以 248046 结束。其余各生成 16 个，合计 505 个，扣除每题首字为 473 个。[原检查](check-before.cjs)错误假定每题都生成到上限，因 [473 与 480 不符](four-failure.txt) 在四路跑完后停止，尚未启动单路短题。[修正](check.cjs)逐请求核对上限、token 数量和停止条件，limit 必须达到上限，eos 必须以模型结束标记结尾。同组所有输入、token 和停止原因仍须完全一致。保留所有原始日志并重新核对，之后再启动短题。

下表按实际生成 token 计速。四路为总吞吐。新题每条输入 26 至 47 个 token，单路与四路均生成 505 个，解码计 473 个。[跨宽度核对](cross-width.json)的 32 条输入、输出及停止原因无差异。长题输入 67、输出 256，首字后 255 个，与 0066 第三版 CPU 输出逐 token 一致。

| 负载 | 每层专家 | 首轮 / 复测 | 合并解码 token/s | 含输入 token/s | 读等待 s | 进程耗时 s | 显存采样最高 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [单路 32 题](short.json) | 42 | [14.08](q8-k42s96-short-a.txt) / [15.22](q8-k42s96-short-b.txt) | 14.63 | 7.69 | 12.54 | 75.48 | 6282 |
| 单路 32 题 | 自动 45 | 14.59 / 13.09 | 13.80 | 7.32 | 12.35 | 78.89 | 6768 |
| [单路 256](long.json) | 42 | 13.47 / 13.93 | 13.69 | 11.07 | 3.22 | 32.48 | 6282 |
| 单路 256 | 自动 45 | 13.76 / 14.01 | 13.88 | 11.21 | 3.11 | 32.37 | 6819 |
| [四路 32 题](four.json) | 42 | 21.65 / 22.20 | 21.92 | 9.88 | 10.02 | 60.57 | 6282 |
| 四路 32 题 | 自动 45 | 20.28 / 21.92 | 21.07 | 9.36 | 9.81 | 64.03 | 6683 |

固定 42 个时短题首字中位数分别为 1.03 / 0.94 秒，步间隔 P95 为 217 / 192 ms。自动 45 个分别为 1.01 / 1.05 秒和 215 / 272 ms。四路固定 42 个首字中位 3.55 / 3.38 秒、P95 为 356 / 341 ms，自动 45 个为 3.45 / 3.48 秒及 385 / 383 ms。完整分轮、CPU 用时、显存采样、工作集峰值和调用统计见汇总及原始日志。

**结论**　增加 405 MiB 热点权重，短题 GPU 分担从 64.87% 增至 66.70%，专家未命中从 18600 降至 17626。读取仅省 0.19 秒，主线程等 GPU 却从 2.71 增至 3.28 秒。短题两轮方向相反，合并解码下降 5.7%。四路两次均下降，合并下降 3.9%。长题合并提高 1.4%，未超过上轮 14.82。固定 42 个短题有一轮达 15.22，合并未达 15，四路未达 25。仅两轮，不能把全部波动归因于显存分配。保留 auto 作为可选诊断，本机仍优先固定 42。下一轮优先检查每层同步和冷专家读取并发。

仅测 Windows 宿主机全 Q8。未验收运行中显存压力切换、长短混合服务、公平性、取消、工作区隔离、2/8 路、来宾或外部最快排名。题集的工作区标记只供回放，不证明服务隔离。原 CPU 路线及其构建产物未改。
