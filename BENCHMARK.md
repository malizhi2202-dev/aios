# AIOS 与 Windows 推理测试报告

**中文** · [English](BENCHMARK.en.md)　|　[逐轮问答](docs/benchmark/viewer.html) · [同机对比](docs/benchmark/compare.html) · [Windows 原始数据](docs/benchmark/results.json)

**AIOS 是操作系统，提供桌面版和经典版。** [桌面版](docs/AIOS-Desktop-C-quickstart.md)提供图形工作台、本机工具和操作审批。[经典版](aios-terminal/README.md)对应独立终端程序 AIOS Terminal，只保留问答和 CPU 推理。

**[推理引擎](aios-inference/README.md)可独立运行。** 两个 AIOS 版本都在来宾中使用 CPU。Windows 原生程序使用本机 CPU 或 NVIDIA GPU，无需启动 AIOS。四种环境共用 [Qwen 计算核心](aios-inference/src/core.rs)，调度、内存和界面开销各不相同。

## 四种运行环境的实测结果

Windows 于 2026-12-16 实测，AIOS 于 12 月 15 日实测。同一份 Qwen3-4B-Instruct-2507 Q4_K_M，单路，单位 tok/s。全程速度含输入处理，解码速度从首 token 后开始计算。

| 运行环境 | 引擎执行路径 | 天空题全程 | 天空题解码 | 摘要全程 | 已验证并发 |
|---|---|---:|---:|---:|---:|
| AIOS 桌面版 | CPU · 8 vCPU，3 GiB，工作台实时刷新 | **16.36** | 17.02 | 14.49 | 1 |
| AIOS 经典版 | CPU · 8 vCPU，3 GiB，终端 | **16.93** | 17.55 | 14.94 | 1 |
| Windows 原生 CPU | Ryzen 9 8945HX · 12 个投影线程 | **21.49** | 22.08 | 18.54 | 8 |
| Windows 原生 GPU | RTX 5070 Laptop · CUDA Tensor | **151.97** | 152.93 | 143.46 | 128 |

Windows CPU 八路合计 **103.65 tok/s**，Windows GPU 128 路合计 **2,450.22 tok/s**。这两项是多请求总量。AIOS 两版均只测单路。下图的 Packed 和 Tensor 是 Windows GPU 的两种实现。

![两版 AIOS 和 Windows 各后端的单路速度与首 token 等待](docs/benchmark/single.svg)

## 先核对精度，再看速度

**本机四种环境共用一份 GGUF。只有两版 AIOS 与 Windows CPU 的主要投影和缓存精度对齐。** 这三条路径的调度方式仍不同。

[读取 GGUF 张量目录](docs/benchmark/weights.cjs)得到 398 个张量，其中 Q4_K 有 216 个、Q6_K 有 37 个、FP32 有 145 个。这是张量个数，不能当作参数比例。Q4_K_M 是混合权重格式，推理还要看激活、累加和 KV 缓存。

| 路径 | 投影输入和运算 | KV 缓存 | 可比范围 |
|---|---|---|---|
| AIOS 桌面版、经典版 | [激活以 INT16 存放](aios-inference/src/kernel.rs)，量化到约 ±8191，INT32 分块累加、FP32 缩放 | [FP16](aios-inference/src/core.rs) | 两版 8 vCPU 使用相同 CPU 精度 |
| Windows CPU | 同一激活量化和数值格式，[多线程投影](aios-inference/src/host/cpu.rs) | FP16 | 与来宾对照数值路径，运行环境不同 |
| Windows GPU · Packed | 分组 INT8 激活，DP4A 整数点积 | [默认 FP32](aios-inference/src/precision.rs) | 与 Tensor 同一 GGUF，内核不同 |
| Windows GPU · Tensor | [主要投影使用 INT8 × INT8、INT32 累加](aios-inference/src/host/resident.cu)，浮点缩放 | 默认 FP32 | 与 CPU 的激活、缓存精度不同 |

**相同权重并不保证相同回答。** 天空题上，Windows CPU 和 Tensor 三轮中有 **0/3** 条输出逐 token 一致，Packed 与 Tensor 为 **3/3**。八路下 Packed 与 Tensor 为 **18/24**。这只是输出一致性，不能推断回答质量。

动图来自独立 VMware 测试副本的显示缓冲区，已压缩等待时间。桌面版回放系统操作题和 Ctrl+A 确认，经典版用模拟扫描码输入拼音和英文。

## AIOS 桌面版与经典版 · 相同 8 vCPU

两版在独立 VMware 测试副本中交替运行。A 轮先[桌面](docs/benchmark/records/cpu8-a-desk.txt)后[经典](docs/benchmark/records/cpu8-a-term.txt)，B 轮先[经典](docs/benchmark/records/cpu8-b-term.txt)后[桌面](docs/benchmark/records/cpu8-b-desk.txt)。每次启动各题预热一次，正式各测三次。上表取每版每题六次中位数，24 条正式回答逐 token 匹配 Windows CPU。查看器按相同 ID 还原文字。

| 天空题 | A 轮全程 | B 轮全程 | 首 token 中位 | 全部 8 核参与的任务 | 逐核回调平均耗时占比 |
|---|---:|---:|---:|---:|---:|
| 桌面版 | 15.75 | 16.52 | 207.05 ms | 9,237 / 11,217 | 84.92% |
| 经典版 | 16.94 | 16.93 | 188.68 ms | 9,237 / 11,217 | 87.33% |

经典版天空题快约 **3.5%**。两版都清空状态后直接传入原题。桌面保留生成时的重绘、取消检测和用户态调度，跳过桌面意图路由和改写。经典版在返回后绘制。回调包含内存等待和宿主机调度停顿，不能据此断定物理核利用率。两版使用 [VMware 日志频率换算](docs/benchmark/cpu8.cjs)，约 2,495 MHz。桌面界面计时函数在测试中返回 3,000 MHz，直接采用会高估约 20.2%。此处已校准，原程序未改。

## Windows 原生终端与 AIOS 经典版实机画面

以下两张图是 12 月 16 日在 Windows 控制台直接运行 [ask.exe](aios-inference/examples/ask.rs) 的截图。CPU 结束后再运行 GPU，各用一个新进程，依次读取[天空题和摘要题](docs/benchmark/records/windows-questions.txt)。首题未预热，终端速度包含流式输出时间。上表仍使用 独立基准程序预热后的三轮中位数。

### Windows CPU · 12 线程

![Windows CPU 原生终端](docs/benchmark/windows-cpu.png)

[CPU 控制台文本](docs/benchmark/records/windows-cpu.txt)记录了两次回答，GPU 投影行数均为 0。

### Windows GPU · CUDA Tensor

![Windows GPU 原生终端](docs/benchmark/windows-gpu.png)

[GPU 控制台文本](docs/benchmark/records/windows-gpu.txt)记录了两次回答，CPU 投影行数均为 0。两种后端的天空题都达到 64 token 上限，摘要均生成 25 token 后结束。

### AIOS 经典版 · 12 vCPU

[天空题](docs/benchmark/aios-sky.png)和[摘要题](docs/benchmark/aios-paper.png)取自核数测试第 3 轮，来自[来宾显示缓冲区](docs/benchmark/records/termcn.txt)。[逐轮查看器](docs/benchmark/viewer.html)可切换本轮各项问答。截图和动图采用自动输入，未测物理键盘、语音和跨系统粘贴。

## Windows 与经典版核数测试的测量条件

- **硬件**　Ryzen 9 8945HX，16 核 32 线程，约 32 GiB 内存。RTX 5070 Laptop GPU，驱动 617.71，可见显存 8,151 MiB。Windows CPU、Tensor、Packed、宽并发、llama.cpp CPU、llama.cpp CUDA 依次运行。
- **模型**　Qwen3-4B-Instruct-2507 Q4_K_M，2,497,281,120 字节。SHA-256 为 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`。同一 GGUF 在不同后端的内部精度和计算顺序可以不同。
- **计时**　模型驻留后预热 1 轮，正式 3 轮。贪心生成，每题最多 64 token，遇到结束符可提前停止。每轮清理请求状态，不重用上轮答案。全程吞吐为输出 token 总数除以请求墙钟时间，包含预填充，不含模型装载、截图及最后绘制。首 token 延迟（TTFT）取首次 token 回调，解码速度为 `(N−1)/(末 token 时间−首 token 时间)`。8 vCPU 对照按 VMware 日志频率换算，独立核数测试用固件校准的 TSC 计时。各列独立取中位数。
- **样本**　单路两题单独计分。2、4、8 路取[固定八题](aios-inference/examples/questions.inc)的前 N 题，第二题为树叶变黄。16–128 路使用[宽并发题集](aios-inference/examples/scale.rs)，不同宽度的题目构成会变化。三轮只反映本机短时表现，未锁定功耗与频率，也没有持续到达的服务流量。

## Windows 单路实测 · 同机对比 llama.cpp

同一份模型、同一台机器、单路贪心生成。天空题输入 16 个 token，输出 64 个。CPU 都配置 12 线程，KV 为 FP16。GPU 组均使用 FP32 KV。

| 运行路径 | 第 1 轮全程 | 第 2 轮全程 | 第 3 轮全程 | 全程中位 tok/s | 解码中位 tok/s |
|---|---:|---:|---:|---:|---:|
| Windows CPU | 21.49 | 21.63 | 21.38 | **21.49** | 22.08 |
| llama.cpp CPU | 15.98 | 15.77 | 15.18 | **15.77** | 15.94 |
| Windows Packed | 87.06 | 90.17 | 90.50 | **90.17** | 95.24 |
| Windows Tensor | 163.94 | 151.97 | 143.53 | **151.97** | 152.93 |
| llama.cpp CUDA | 101.11 | 75.85 | 75.82 | **75.85** | 76.58 |

**相对 llama.cpp**，CPU 全程快 36.3%，解码快 38.5%。Tensor 全程快 100.4%，解码快 99.7%。变化率按两边中位数相除后减一计算。CUDA 对照各轮波动较大，结论限于本题。

CPU 三轮都从第 38 个 token 开始出现差异，一边写“不同颜色”，另一边写“不同波长”。Tensor 与 llama.cpp CUDA 三轮输出完全一致。两题均无跨请求缓存命中。摘要题遇结束符提前停止，未用于计算上述提升。

本引擎在进程内计时。llama.cpp 使用服务器内部计时，全程为 64 ÷（提示处理秒数 + 生成秒数），解码为 63 ÷ 生成秒数，不含 HTTP。双方请求上下文为 128，llama.cpp 实际分配 256。计时边界与内部算子有差异。

[llama.cpp CPU](docs/benchmark/records/llama-cpu.json) · [llama.cpp CUDA](docs/benchmark/records/llama-cuda.json) · [运行日志](docs/benchmark/records/llama-runtime.txt) · [单路测试脚本](docs/benchmark/llama-cpu.ps1)

## Windows CPU · 线程与请求数

Windows 原生引擎用 12 个投影线程处理最多 8 个活跃请求。线程承担矩阵计算，一路代表一个请求。当前[服务](aios-inference/src/service.rs)的默认容量是 8 路。8 路下每轮输出 495 个 token，三轮总吞吐中位数是单路天空题的 4.82 倍，首 token 等待随并发增加。

| 活跃请求 | 合计 tok/s | 请求解码中位 tok/s | TTFT 中位 ms | 整批 ms |
|---:|---:|---:|---:|---:|
| 1 | 21.49 | 22.08 | 105.63 | 2,978 |
| 2 | 31.57 | 18.28 | 178.29 | 3,516 |
| 4 | 57.71 | 16.91 | 372.31 | 4,142 |
| 8 | 103.65 | 15.45 | 697.28 | 4,776 |

![CPU 并发与来宾核数扫描](docs/benchmark/cpu.svg)

**Windows CPU 已启用本机优化。** [Release 构建](docs/benchmark/records/cpu-build.json)使用 `-C target-cpu=native`。[运行日志](docs/benchmark/records/cpu.txt)确认实际选中 AVX-512 VNNI，16 行重排共 2,545,867,520 字节，主调线程已绑核，GPU 投影为 0。

单路指一个请求。[线程池](aios-inference/src/host/cpu.rs)配置 12 个线程，小批量投影最多用 8 个。推测宽度为 3，天空题每轮 48 次前向，64 个输出 token 中有 16 个通过候选验证。

## Windows GPU · 多路吞吐与等待时间

![GPU 并发吞吐及首 token 等待](docs/benchmark/scale.svg)

| 路数 | 合计 tok/s | 合计 ÷ 路数 | TTFT P50 ms | TTFT P95 ms | TPOT P50 ms |
|---:|---:|---:|---:|---:|---:|
| 16 | 1,356.61 | 84.79 | 68.75 | 68.75 | 10.84 |
| 32 | 1,845.16 | 57.66 | 142.34 | 142.35 | 15.32 |
| 64 | 2,255.94 | 35.25 | 223.01 | 272.19 | 24.81 |
| 96 | 2,423.75 | 25.25 | 318.01 | 372.73 | 34.54 |
| 128 | 2,450.22 | 19.14 | 428.82 | 428.88 | 45.82 |

**128 路是本次验证上限。** 每轮 8,124 个 token，三轮分别达到 2,503.72、2,450.22、2,432.63 tok/s。所有宽度均和[独立贪心参考](docs/benchmark/records/greedy.ids)逐 token 一致。128 路时后端报告权重 2.49 GB、KV 3.36 GB，这两项不包含全部显存开销。分位数先在每轮内计算，再取三轮中位数。每路均摊值不代表逐请求解码速度。

- **Packed 与 Tensor**　Packed 使用 DP4A。Tensor 采用 INT8 Tensor Core 和融合算子。两者八路合计分别为 280.89 和 645.54 tok/s。
- **减少提交开销**　合并页表、旋转参数、行号和 token 上传，设备端提取嵌入，使用 CUDA Graphs。本次 [Tensor 计数器](docs/benchmark/records/tensor.txt)记录 10 张图和 719 次回放。
- **减少重复前向**　复用模板、合并 QKV 投影。128 路时没有提出推测候选。

## AIOS 经典版 · 3 GiB 下的独立核数测试

[独立程序目录与操作说明](aios-terminal/README.md) · [Cargo 项目](aios-terminal/Cargo.toml) · [交互版启动记录](docs/benchmark/records/termuser.txt)

[独立 EFI](aios-terminal/src/main.rs) 退出固件启动服务后直接运行 CPU 推理。它从单独的原始模型盘读取并校验权重，使用 2 MiB 页映射、26 MiB 临时区和 [SMP 工作线程](desktop-c/src/arch/smp.rs)。引导分区仅存 EFI 程序。运行期不挂载文件系统，不启动桌面、网络或应用服务。

| vCPU | 天空 TTFT ms | 天空解码 tok/s | 天空全程 tok/s | 摘要全程 tok/s |
|---:|---:|---:|---:|---:|
| 4 | 391.25 | 13.47 | 12.62 | 10.16 |
| 8 | 246.28 | 15.27 | 14.64 | 12.53 |
| 12 | 245.06 | 14.84 | 14.25 | 13.16 |
| 16 | 228.49 | 14.94 | 14.33 | 12.63 |

本节为独立核数测试，采用固件校准计时，未加入逐核统计。与上方两版同配置对照分开记录。独立程序首次在 12 vCPU 下运行，天空题和摘要分别达到 **14.95 和 13.53 tok/s**。上表使用相同的测试盘按 4、8、16、12 vCPU 逐台复测，保留两次 12 vCPU 结果以展示波动。五次启动共 30 条正式输出均与 Windows CPU 逐 token 一致。终端一次回答一个请求。**2 GiB 复测失败**，日志为 [insufficient-memory](docs/benchmark/records/termram.txt)。仅权重就约 2.33 GiB，移除桌面仍不足以容纳整个模型。

## 项目的设计贡献与计算方法

以下记录具体实现和本项目的推导。分页 KV、SIMD、CUDA Graphs和推测解码是已有技术，未做全球首创或专利检索。

1. **按工作区共享完整 KV 页**。只有工作区、父页和 token 序列匹配才共享不可变页。完整命中还需在精确的提示词边界保存已验证的下一个 token。[实现与边界](aios-inference/README.md)
2. **同一次前向里的预算分配**。先为预填充和每个活跃请求的必要预测留位，再逐路分配验证位。输入上限 192，超过 96 个活跃请求时优先满足每路一次必要预测。[调度实现](aios-inference/src/service.rs)
3. **辅助计算的盈亏判据**。若原总耗时为 `T₀`、前向次数为 `F₀`、辅助路径每轮净开销为 `δ`，目标加速比为 `s`，则可接受轮数为 `Fmax = floor(T₀ / [s × (T₀/F₀ + δ)])`。

4. **桌面应用能力协议**。[AIOS-CAP/v1](docs/APP-DEVELOPMENT.md) 将应用动作编码成固定的 192 字节记录，用 32 位 FNV-1a 检测数据损坏。经典版不加载这套应用协议。

## 如何复现

Windows x64、PowerShell 7、Rust（Windows 本轮 1.100.1） 与已缓存依赖。终端需要安装 `x86_64-unknown-uefi` 目标。终端 AVX2/FMA 编译参数有未来 ABI 兼容性警告。模型放入 `models/`，先核对上述摘要。对照脚本使用 Ollama 附带的 llama-server（aa16847d7），CUDA 组加载 cuda_v13。每个命令完成后再运行下一条。

```powershell
$env:RUSTFLAGS='-C target-cpu=native'
$env:AIOS_CPU_REPACK='1'
$env:AIOS_CPU_AVX2_ONLY='0'
$env:AIOS_CPU_NO_PIN='0'
$env:AIOS_CPU_FORECAST='3'
$env:AIOS_PINNED='1'
$env:AIOS_DISABLE_GRAPHS=$null
$env:AIOS_CPU_THREADS='12'
$model=(Resolve-Path './models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf').Path
cargo build --locked --offline --manifest-path aios-inference/Cargo.toml --release --features host --example report --example scale
$bin='./aios-inference/target/release/examples'
& "$bin/report.exe" $model cpu '1,2,4,8' 3
& "$bin/report.exe" $model tensor '1,2,4,8' 3
& "$bin/report.exe" $model packed '1,2,4,8' 3
& "$bin/scale.exe" $model --decode ./docs/benchmark/records/greedy.ids '16,32,64,96,128' 3
$run=Get-Date -Format yyyyMMdd-HHmmss
./docs/benchmark/llama-cpu.ps1 -Model $model -OutDir ./output/cpu-$run
./docs/benchmark/llama-cpu.ps1 -Cuda -Model $model -OutDir ./output/cuda-$run
```

在没有运行其他虚拟机时构建经典版独立终端。目标目录需为新目录，已有对应模型盘可直接使用。

```powershell
$env:RUSTFLAGS=''
./desktop-c/scripts/build-qwen-disk.ps1 -Source $model -Destination ./aios-terminal/dist/terminal-model
$disk='./aios-terminal/dist/terminal-model/model.vmdk'
./aios-terminal/scripts/build-terminal.ps1 -ModelDisk $disk -OutDir ./aios-terminal/dist/terminal-live -Cpus 12
./aios-terminal/scripts/build-terminal.ps1 -ModelDisk $disk -OutDir ./aios-terminal/dist/terminal-test -Cpus 12 -Benchmark
```

打开对应目录的 `AIOS-Terminal.vmx`。交互版使用 Enter 发送、Esc 取消、Ctrl+Space 切换拼音，输入上限 128 UTF-8 字节，交互输出上限 96 token。当前轮询键盘并让工作核等待新任务，空闲时也会消耗 CPU。测试版自动运行两题，看到 `BENCH DONE` 后可用 Node 20+ 执行 `node docs/benchmark/frames.cjs aios-terminal/dist/terminal-test/guest.log capture` 导出截图。不要将测试版用作日用镜像。

执行 `node docs/benchmark/weights.cjs` 可检查本机 GGUF 权重格式。执行 `node docs/benchmark/verify.cjs` 可离线核查统计、并发参考、来宾日志与本文链接。PowerShell 7 下执行 `./docs/benchmark/publish.ps1` 可生成本地双语 HTML 报告。

[桌面与内核](docs/AIOS-Desktop-C-quickstart.md) · [推理引擎](aios-inference/README.md) · [3,200 项桌面测试说明](desktop-c/tests/dialog_suite/README.md) · [测试规范](AIOS-TESTING.md) · [路线图](ROADMAP.md)

原有 Agent 测试入口为 `cargo test --manifest-path desktop-c/Cargo.toml --test agent_harness`。仓库不含本地工具链、GGUF 权重、虚拟机磁盘。测试目录中的签名密钥仅供测试使用。
