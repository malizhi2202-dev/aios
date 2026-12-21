# AIOS Lab 自研通用推理引擎

在 Windows x64 上使用同一份 `aios-lab.exe`。通过模型结构、权重格式和分词器选择推理路径。35B 的专家布局和显存策略只在对应模型上使用。原 CPU、CUDA 和 CUDA＋CPU 引擎随 `refs/heads/dev` 冻结。

| 模型 | 文本入口 | 当前实测范围 |
|---|---|---|
| Qwen3-4B-Instruct-2507 Q4_K_M | `4B` | CPU 或 CPU＋DX12，8 线程，FP16 分页 KV，253 个矩阵重排 |
| Qwen3-0.6B Q4_K_M | `0.6B` | CPU 或 CPU＋DX12，8 线程，FP16 分页 KV，197 个矩阵重排 |
| Qwen4-35B-A3B 全 Q8 | `35B` | 10 个 CPU 线程，D3D12 词表和热点专家，Q8 MTP |
| 其他兼容模型 | `generate` 加模型路径及分词后的 ID | 通用 CPU 加载和生成。已测试合成 Llama 结构及合成 MoE，其他真实权重需逐个核验 |

## 从仓库根目录运行

使用 Visual Studio x64 C++ Build Tools、带 dxc 的 Windows SDK、Rust 和 Node.js，保留完整 Git 历史与本地模型。以下构建只需执行一次，开启本机 CPU 指令优化。

```powershell
tools/Build-Qwen4Dx.cmd general
if ($LASTEXITCODE) { throw 'Build failed' }
node aios-inference-lab/ask.cjs 4B "解释一下什么是共振。" 128 dx12
node aios-inference-lab/ask.cjs 0.6B "介绍下共振。" 256 dx12
node aios-inference-lab/ask.cjs 35B "键盘有啥特点？" 128
```

[文本入口](ask.cjs)每次启动一个进程。小模型分别从 `models/` 下同名 GGUF 读取各自的词表和权重。0.6B 可能先输出思考内容。35B 使用本机 8 GB 显存配置，需准备 `models/qwen4-parts`、`output/qwen4-q8-v1`、`output/qwen4-mtp-q8-v1` 和 0066 热点表。仅支持单行问题，输入和生成上限合计不超过 2048 token。35B 分词脚本显式调用新程序，不会回退到旧程序。

## Qwen3 的混合推理

| 模型 | 纯 CPU 单路 | CPU＋DX12 单路 | 单路变化 | 固定题 / 新题 |
|---|---:|---:|---:|---|
| Qwen3-0.6B | 116.64 | 152.96 | +31.14% | 32/32、32/32 一致 |
| Qwen3-4B | 17.83 | 19.44 | +9.04% | 32/32、32/32 一致 |

单位为 token/s。Ryzen 9 8945HX、32 GB、RTX 5070 Laptop 8 GB，模型加载后连续回答 32 题，每题生成 16 token，统计首字后速度。CPU 与混合各两轮，关闭外部资源轮询。两种模型均逐 token 对照。**连续单路可开启 DX12**。2 和 4 路复测增幅不稳定，8 路抽测 0.6B、4B 分别慢 8.69%、4.78%。混合路径还有设备初始化开销，默认保留 CPU。

小模型的末尾参数可选 `cpu`、`dx12` 或 `verify`。省略时读取 `AIOS_LAB_GGUF_DX12`，未设置时默认 CPU。选用 DX12 后，CPU 负责嵌入、注意力、前馈网络和 KV，显卡执行整张 Q6_K 词表的投影和分组取最大值，CPU 选出最终 token。4B 和 0.6B 在显卡上的词表副本分别约 400 和 160 MiB，另有运行时开销。只验证了表中两份 GGUF。当前混合路径需要按本机 AVX-512 VNNI 指令集编译的程序、支持相应着色器的 DX12 设备和配套的 `aios_dx12.dll`，显式启用失败会报错。

使用 `generate` 时，环境变量的三个取值为 `off`、`head`、`verify`。`verify` 额外回读全部分数与 CPU 逐位比较，只用于排查差异。开启 `AIOS_LAB_TIMING=1` 可在标准错误中查看加载时间、首字时间和生成间隔。退出时查看 `dx6_calls` 确认实际调用。

```powershell
$env:AIOS_CPU_TILE_MODE='matrix'
$env:AIOS_LAB_GGUF_DX12='head'
$env:AIOS_LAB_TIMING='1'
$ids=Get-Content docs/benchmark/inference-sets/records/0083-gguf-dx/short.ids -TotalCount 3
($ids[1..2] -join '|') | & output/aios-lab/release/aios-lab.exe generate models/Qwen3-0.6B-Q4_K_M.gguf 16 8
Remove-Item Env:AIOS_LAB_GGUF_DX12, Env:AIOS_LAB_TIMING, Env:AIOS_CPU_TILE_MODE
```

同一行以 `|` 分隔 2 至 8 个请求，每路独立 KV、固定相同输出长度。批处理暂不接受停止 ID，也不支持运行中加入请求。批次计时覆盖预填充到最后一个 token。[逐位验证与边界用例](../docs/benchmark/records/20261221-gguf-dx/README.md) · [单路和批处理实测](../docs/benchmark/inference-sets/records/0083-gguf-dx/README.md)

## 其他模型与连续请求

通用 CPU 命令为 `aios-lab.exe generate MODEL MAX_NEW THREADS [STOP_ID,...]`。使用可信本地权重。模型只加载一次，每行输入一个独立请求的十进制 token ID，空格分隔。每题清空 KV，输出一行 JSON，含输入长度、停止原因和生成 ID。若指定停止 ID，输出包含该 ID，未指定则生成到上限。

```powershell
$exe='output/aios-lab/release/aios-lab.exe'
Get-Content docs/benchmark/inference-sets/records/0054-gguf-resident/ids.tsv |
  & $exe generate models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf 16 8 151645,151643
```

使用其他模型时请替换文件、分词器、模板及停止 ID。加载器支持识别 GGUF、Safetensors、AIOS 和部分 ONNX 权重，自研 ONNX 文件解析器不调用 ONNX Runtime。容器可识别不能保证架构、张量布局和量化都兼容。适配新架构时，先用已知输出验证 token，再测性能。[初版 CPU 及 35B 验证记录](../docs/benchmark/records/20261221-general-lab/README.md)

## 35B 专项和早期命令

早期测试使用的 `qwen4-lab.exe` 仍由同一份实验代码构建。

[工作区目标](../docs/AIOS-Qwen4-35B-goals.md) · [CPU 预读结果](../docs/benchmark/inference-sets/records/0063-lab-q8/README.md) · [Q8 混合推理](../docs/benchmark/inference-sets/records/0064-dx-q8/README.md) · [0065](../docs/benchmark/inference-sets/records/0065-lab-formats/README.md) · [Q4 D3D12](DX12.md)

原引擎保持原状。实验目录里的 Rust、HLSL 和 C++ 为开发入口。`prepare.cjs` 从本地 Git 对象 dc990507d0295199b2dd830111246038c8ab6856 只读提取共享 CPU 模块，用本目录源码生成 output/35-lab-src。需保留这个提交，勿直接编辑生成目录。每次修改后先重新生成。旧 GPU、CUDA、PTX 模块均不在构建清单中。sha2 用于文件和配置摘要。

## Windows x64 全 Q8 单路

在仓库根目录使用 PowerShell，沿用现有 Q8_0 权重和 Q8 MTP 文件。原生构建针对本机指令集，不能直接分发到不同指令集的机器。输入组装使用原有分词脚本，打开独立程序。

```powershell
node aios-inference-lab/prepare.cjs
if ($LASTEXITCODE) { throw 'Missing CPU snapshot' }
$env:RUSTFLAGS='-C target-cpu=native'
cargo build --release --offline --locked --manifest-path aios-inference-lab/Cargo.toml --target-dir output/35-lab
if ($LASTEXITCODE) { throw 'Build failed' }
$env:AIOS_QWEN4_EXE='output/35-lab/release/qwen4-lab.exe'
$env:AIOS_CPU_WEIGHTS='q8'
$env:AIOS_CPU_JOINT='1'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_CPU_RESIDUAL_DIR='off'
$env:AIOS_Q4_GPU_HEAD='0'
$env:AIOS_Q4_DX12='off'
$env:AIOS_LAB_Q8_DX12='off'
$env:AIOS_Q4_THREADS='8'
$env:AIOS_QWEN4_PREFILL='chunked'
$env:AIOS_CPU_HEADER='1'
$env:AIOS_CPU_WAVE='1'
$env:AIOS_LAB_Q8_LOOKAHEAD='0'
node tools/qwen4-cpu.cjs --set=docs/benchmark/inference-sets/records/0063-lab-q8/short.tsv 16 88
```

`AIOS_LAB_Q8_LOOKAHEAD` 为 1 或 2 时，仅在小批量、直接读 Q8 专家、联合解码的打分阶段预测读取，注意力后重算路由。其他实验开关为 `AIOS_CPU_VECTOR_TOP=1`（AVX-512 选词）、`AIOS_CPU_Q8_MMAP=1`（按需映射，首轮风险较大）、`AIOS_CPU_MTP_MARGIN`（首步草稿门槛，默认 1.5）。正式对照使用脚本中清理过的环境和固定权重。

## 全 Q8 的 GPU 词表投影

在上述环境下改用 `.\tools\Build-Qwen4Dx.cmd`，确认成功后设置 `AIOS_QWEN4_EXE=output/35-lab-dx/release/qwen4-lab.exe`、`AIOS_LAB_Q8_DX12=head`。首次校验用 `AIOS_DX_VERIFY=1`，逐位核对 248320 个词的分数和最终选词，测速设 0。检查 dx12_device、dx12_mode、dx12_calls 和 checked 日志。CPU 仍计算专家、注意力及 MTP。全 Q8 仅支持 head，`AIOS_DX_EXPERT_LAYERS` 须为 0。禁止启用旧的 GPU 输出层。

## 全 Q8 的 GPU 词表和热点专家

[0066 的同题对照、显存限制和逐位核对](../docs/benchmark/inference-sets/records/0066-q8-hot/README.md)。在仓库根目录新开 PowerShell，使用上面的本机工具链和模型。程序与 DLL 要一起重建，旧 DLL 缺少本轮接口。下列配置让 GPU 承担每层常用的 42 个专家，CPU 处理其他专家、共享分支、注意力和 MTP。仅在全 Q8 下启用。

```powershell
.\tools\Build-Qwen4Dx.cmd hot3
if ($LASTEXITCODE) { throw 'Build failed' }
$d='docs/benchmark/inference-sets/records/0066-q8-hot'
$env:AIOS_QWEN4_EXE='output/35-lab-hot3/release/qwen4-lab.exe'
$env:AIOS_CPU_WEIGHTS='q8'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_CPU_JOINT='1'
$env:AIOS_Q4_THREADS='8'
$env:AIOS_CPU_WAVE='1'
$env:AIOS_CPU_HEADER='1'
$env:AIOS_QWEN4_PREFILL='chunked'
$env:AIOS_Q4_PRELOAD='off'
$env:AIOS_CPU_RESIDUAL_DIR='off'
$env:AIOS_CPU_Q8_MMAP='0'
$env:AIOS_CPU_VECTOR_TOP='0'
$env:AIOS_Q4_GPU_HEAD='0'
$env:AIOS_Q4_DX12='off'
$env:AIOS_DX_EXPERT_LAYERS='0'
$env:AIOS_LAB_Q8_DX12='head'
$env:AIOS_LAB_Q8_LOOKAHEAD='0'
$env:AIOS_LAB_HOT_PROFILE="$d/routes.tsv"
$env:AIOS_LAB_HOT_K='42'
$env:AIOS_DX_VERIFY='0'
node tools/qwen4-cpu.cjs "--set=$d/short.tsv" 16 96
```

0066 第三版的 `AIOS_LAB_HOT_K` 支持 1 到 42，未指定时为 24。每增加一个名额，40 层合计增加 135 MiB 显存。上传前检查本地预算，保留 128 MiB，余量不足时中止。可降为 36，并将最后的 CPU 缓存参数改为 88。用 `AIOS_DX_VERIFY=1` 和 `quick.tsv` 让 CPU 同步复算检查。确认日志中 `hot_k`、`hot_vectors` 和 `hot_checked` 符合预期，测速时关闭复算。移除 `AIOS_LAB_HOT_PROFILE` 后只跑 GPU 词表，再把 `AIOS_LAB_Q8_DX12` 设为 `off` 可测 CPU 对照。实验开关均未写入原引擎。

复现第三版单路 256 token 的 10 线程候选时，沿用上述环境，关闭公共头并换成长回答输入。两轮 14.84 / 14.80，合并 14.82 token/s，仅代表该题的首字后解码速度。

```powershell
$env:AIOS_Q4_THREADS='10'
$env:AIOS_CPU_HEADER='0'
node tools/qwen4-cpu.cjs "--set=$d/../0050-accept/long.tsv" 16 96
```

## 按启动时的显存预算选择热点容量

[0067 对照与复现](../docs/benchmark/inference-sets/records/0067-q8-room/README.md)。新版源码在上面的全 Q8 混合配置基础上支持 `AIOS_LAB_HOT_K=auto` 或 1 到 45 的整数。构建参数只选择输出目录。回放旧版源码的办法见报告。以下示例沿用上面的热点档案、模型和 CPU 设置。

```powershell
.\tools\Build-Qwen4Dx.cmd room
if ($LASTEXITCODE) { throw 'Build failed' }
$env:AIOS_QWEN4_EXE='output/35-lab-room/release/qwen4-lab.exe'
$env:AIOS_LAB_HOT_K='auto'
$env:AIOS_CPU_WAVE='1'
$env:AIOS_Q4_THREADS='10'
$env:AIOS_CPU_HEADER='1'
node tools/qwen4-cpu.cjs --set=docs/benchmark/inference-sets/records/0067-q8-room/short.tsv 16 96
```

从日志的 `hot_room_mib`、`requested_k` 和 `hot_k` 核对预算、请求值和实际装入容量。auto 保留 128 MiB，按剩余预算取整，上限 45，低于一个槽时中止。固定整数不自动缩小。容量只在启动时选择，未默认开启。单路长题在这台机器上仅有小幅改善，4 路建议先用 8 线程、固定 42 个。

## 全 Q8 冷专家就绪后立即计算

[0068 同版开关对照](../docs/benchmark/inference-sets/records/0068-q8-cold/README.md)。本轮代码在独立目录覆盖共享的 expert.rs，使用已有读取线程。仅在启用全 Q8 的 GPU 热点档案并显式设置 `AIOS_LAB_COLD_FUSE=1` 时生效。设置为 0 则沿用整批读取后计算的调度。以下命令沿用上面的全 Q8、MTP、D3D12 词表、冷热分工和预填充设置。运行目录为仓库根。

```powershell
.\tools\Build-Qwen4Dx.cmd cold
if ($LASTEXITCODE) { throw 'Build failed' }
$env:AIOS_QWEN4_EXE='output/35-lab-cold/release/qwen4-lab.exe'
$env:AIOS_LAB_HOT_PROFILE='docs/benchmark/inference-sets/records/0066-q8-hot/routes.tsv'
$env:AIOS_LAB_HOT_K='42'
$env:AIOS_LAB_COLD_FUSE='0'
$env:AIOS_CPU_HEADER='1'
$env:AIOS_Q4_THREADS='10'
$env:AIOS_CPU_WAVE='1'
$env:AIOS_DX_VERIFY='0'
node tools/qwen4-cpu.cjs --set=docs/benchmark/inference-sets/records/0068-q8-cold/short.tsv 16 96
```

2 / 4 / 8 路将 `AIOS_Q4_THREADS` 设为 8，`AIOS_CPU_WAVE` 设为相应路数。测试 256 上限时改回单路和 10 线程，`AIOS_CPU_HEADER=0`，换用 `docs/benchmark/inference-sets/records/0050-accept/long.tsv`。启用新路径时检查退出日志的 `cold_jobs`、`cold_rows`、`cold_join_ms`。单路短题保持关闭时两轮达到 15.42 / 15.34 token/s。长回答开启时两轮为 14.67 / 15.03，仍需更多长题复核。

8 路全 Q8 在同机同题上单独比较线程数后，推荐先试 12 个 CPU 工作线程。继续使用上面的 `cold` 程序和 42 个热点配置，保持 96 个 CPU 槽。

```powershell
$env:AIOS_CPU_HEADER='1'
$env:AIOS_Q4_THREADS='12'
$env:AIOS_CPU_WAVE='8'
$env:AIOS_LAB_COLD_FUSE='1'
node tools/qwen4-cpu.cjs --set=docs/benchmark/inference-sets/records/0068-q8-cold/short.tsv 16 96
```

[12 线程复测](../docs/benchmark/inference-sets/records/0068-q8-cold/t12-summary.json)的固定线程对照为关闭 23.95、开启 25.51 token/s，开启时连同线程扫描的四轮合并为 25.27 token/s。均为 8 路合计、首字后的生成速度。切回单路短题时恢复 10 线程、1 路并关闭冷专家回调。

## 35B 联合推理的 KV 精度

默认 FP32。在 PowerShell 设置 `$env:AIOS_LAB_KV="fp16"` 后调用上面的 35B 命令，可切换主模型和 MTP 的 KV 存储。设为 `fp32` 恢复。全 Q8 权重不变。新题有 4/32 道输出不同，详见 [0085](../docs/benchmark/inference-sets/records/0085-q8-kv/README.md)。

## 35B 全 Q8 的四个可选开关

以下通过批量入口调用独立的 aios-lab.exe。先按前文构建并准备本机权重。建议在单独的 PowerShell 会话中执行，避免继承其他实验参数。

| 环境变量 | 开启值 | 适用范围 |
|---|---|---|
| AIOS_LAB_KV_DIRECT | 1 | 配合 AIOS_LAB_KV=fp16 和 AVX-512F，寄存器内把半精度历史转为 FP32 点积和累加 |
| AIOS_LAB_KV_PAGES | 1 | 只读共享应用提供的公共头，每页 8 个位置。独立续写和回滚 |
| AIOS_CPU_WAVE_DEPTH | 8 | 每路最多 8 个连续草稿候选，每批含主位置总计不超过 16。原默认 auto |
| AIOS_LAB_REUSE_ROWS | 1 | 全 Q8 热点路径，同层同批、激活逐位相同且所选专家顺序一致才复用 CPU 和 GPU 专家的输出 |

```powershell
$env:AIOS_QWEN4_EXE='output/aios-lab/release/aios-lab.exe'
$env:AIOS_CPU_WEIGHTS='q8'
$env:AIOS_CPU_HEADER='1'
$env:AIOS_CPU_JOINT='1'
$env:AIOS_CPU_WAVE='2'
$env:AIOS_Q4_THREADS='10'
$env:AIOS_Q4_PRELOAD='off'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_QWEN4_PREFILL='chunked'
$env:AIOS_LAB_Q8_DX12='head'
$env:AIOS_LAB_HOT_PROFILE='docs/benchmark/inference-sets/records/0066-q8-hot/routes.tsv'
$env:AIOS_LAB_HOT_K='42'
$env:AIOS_LAB_KV='fp16'
$env:AIOS_LAB_KV_DIRECT='1'
$env:AIOS_LAB_KV_PAGES='1'
$env:AIOS_CPU_WAVE_DEPTH='8'
$env:AIOS_LAB_REUSE_ROWS='1'
node tools/qwen4-cpu.cjs --set=docs/benchmark/inference-sets/records/0086-q8-share/fixed.tsv 16 96
```

查看 kv_direct、sealed_pages、extra5_8、kept5_8、cpu_saved 和 gpu_saved 核实触发。关闭三个布尔开关时设为 0，深度恢复 auto，KV 默认 fp32。[0086 逐项测试和组合验证](../docs/benchmark/inference-sets/records/0086-q8-share/README.md)以原 FP16 为基线。FP16 与 FP32 的历史输出差异见 0085。
