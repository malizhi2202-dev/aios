# AIOS Lab 自研通用推理引擎

**当前工作区为 0098。** 全 Q8 三项组合 `mix` 的历史单路、2 路、4 路、8 路成绩分别为 **18.88 / 20.55 / 26.49 / 28.98 token/s**。原清单 33 项源码和构建文件全部匹配，EXE 与 DX12 DLL 采用已核验的重编版。[工作区恢复与本次复测](../docs/benchmark/records/lab-restore-0098-active/README.md)。

从仓库根目录使用以下入口，`--workspace` 校验并调用当前工作区构建。交互输入 `/exit` 退出。回放的路数可选 1、2、4、8，一次只运行一个进程。

```powershell
node tools/qwen4-history.cjs 0098 --workspace --check
node tools/qwen4-history.cjs 0098 --workspace --wave=1 --trace
node tools/qwen4-history.cjs 0098 --workspace --wave=8 --replay
```

上述入口为 0098 选用 K42、每层 104 槽、热专家紧凑布局、共享专家并行和状态双缓冲。直接运行 `q8-auto.cjs` 仍采用原版的自动参数，三项实验开关默认关闭。使用 `--replay` 可按历史并发重新组批。两路在原对照中下降 3.81%，此处按原组合保留，未引入后续版本的两路限制。

**还原 0098**　检出标签 `lab-0098-mix-20261222` 后，在仓库根目录执行 `node tools/restore-0098.cjs`，可恢复同一份已测程序和 DX12 DLL。模型权重另存于本机。[完整还原步骤](../docs/benchmark/records/lab-restore-0098-active/release/README.md)。

**复现历史并发**　请核对每批 `schedule` 中的实际路数和启动时的 `cap`。旧版本只保留实验资料。使用当前 0098 的命令见上文。[入口修复、容量差异和复审数据](../docs/benchmark/records/lab-q8-restore-0097-0098/review/README.md)。

**35B 全 Q8 历史参照**　0097 默认组合 1/2/4/8 路为 **18.92 / 23.05 / 26.78 / 27.88 token/s**。0098 另一套手动组合八路为 **28.98**。[逐轮比较和复核命令](../docs/benchmark/qwen4-q8-reference.md)同时给出本轮变化与历史差距。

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

## 35B 分层 IQ3 实验

独立 Lab 支持在 Q8 底座上把指定层的路由专家替换为 GSQ-RCO 权重。第 7 层三个投影均为 IQ3_S，第 13 层的 gate/up 是 IQ3_XXS、down 是 IQ3_S，第 37 层三个投影均为 IQ3_XXS。这里的层号从零开始。仍需本地原始模型、Q8 主模型缓存和 Q8 MTP，默认不替换任何层。[头部布局](gsq-layout.json)只对应 [固定权重版本](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/38e9fe264223145a2c0b52e77d569da0a1161e9f)。

在仓库根目录的新 PowerShell 会话中运行。下载工具按 4 MiB 区间断点续传，完整文件和下载片段都留在 models 下。启动时逐文件核对本地 SHA-256。

```powershell
tools/Build-Qwen4Dx.cmd general
if ($LASTEXITCODE) { throw 'Build failed' }
node aios-inference-lab/gsq.cjs fetch 7,13,37
if ($LASTEXITCODE) { throw 'GSQ fetch failed' }
$env:AIOS_QWEN4_EXE='output/aios-lab/release/aios-lab.exe'
$env:AIOS_CPU_WEIGHTS='q8'
$env:AIOS_CPU_RESIDUAL_DIR='off'
$env:AIOS_CPU_JOINT='1'
$env:AIOS_CPU_WAVE='1'
$env:AIOS_CPU_HEADER='1'
$env:AIOS_Q4_PRELOAD='off'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_Q4_THREADS='10'
$env:AIOS_QWEN4_PREFILL='chunked'
$env:AIOS_LAB_Q8_DX12='head'
$env:AIOS_LAB_HOT_PROFILE='docs/benchmark/inference-sets/records/0066-q8-hot/routes.tsv'
$env:AIOS_LAB_HOT_K='36'
$env:AIOS_LAB_GSQ_LAYERS='7,13,37'
$env:AIOS_LAB_GSQ_GPU='1'
node tools/qwen4-cpu.cjs '请列出三种适合新手的室内植物。' 64 96
```

* 将 `AIOS_LAB_GSQ_GPU` 设为 0，可用 CPU 计算所选层的路由专家。其他层仍按原配置运行。将 `AIOS_LAB_GSQ_VERIFY` 设为 1 时须开启 GSQ GPU，逐投影与 CPU 逐位核对，计时前关闭。清除这三个 GSQ 环境变量恢复 Q8。
* GPU 用 DX12 计算 gate、up、down，CPU 处理 SiLU 和按路由顺序求和。每次派发都传回结果，显存中按 32 行重排，CPU 保留压缩原件。选择层过多可能超过 DX12 预算。已替换层跳过 Q8 热点上传。K 值按原 40 层容量公式保守限制。
* 日志中 `wfmt=Q8` 指底座。看 `gsq_upload`、`gsq_gpu_vectors`、`gsq_checked` 和 `gsq_layer` 核对投影格式、执行设备和校验数。不能和 Q8 mmap、残差、分阶段缓存、动态层槽位或旧单层开关同时启用。尚不支持整份 GGUF、其他专家格式或 DFlash2。

参见[权重、功能验证与复现](../docs/benchmark/records/lab-iq3-02/README.md)和[生成性能](../docs/benchmark/inference-sets/records/0088-iq3/README.md)。

### 0089 单次提交实验

在上述三层 GPU 配置中，加上 `$env:AIOS_LAB_GSQ_CHAIN='1'` 后再次启动。开启后 gate、up 与激活、down、按序归约四次派发在一个 DX12 命令列表中完成，主机只等待一次。设回 0 恢复原有逐投影回读。该选项仅作用于 GSQ 专家，默认关闭。

核对日志 `gsq_chain=true`、`submissions` 和 `gsq_ms`。开启 AIOS_LAB_GSQ_VERIFY 时，投影与按序归约对相同输入逐位检查，GPU SiLU 与 CPU 的数值差另外记录为 `mid_changed`、`mid_max`、`final_changed`、`final_max`。关闭验证时这些差异计数为零，表示未测。实测三层合并 13.33 → 14.23 token/s，32 道新题中一题改变输出。[0089 测试条件和限制](../docs/benchmark/inference-sets/records/0089-gsq-chain/README.md)。

### 0087 单层兼容入口

在已有 Q8 主模型、原始 BF16 文件和 Q8 MTP 的基础上，只替换从零编号的第 37 层全部路由专家。CPU 从 IQ3_XXS 直接计算三个投影。主干和其他层沿用原有配置，DX12 仅算词表。默认关闭。此入口不支持整份混合 GGUF，也未实现 DFlash2。

在仓库根目录的干净 PowerShell 会话中运行。首次 `fetch` 使用 curl.exe 下载固定版本的三个字节区间，约 294 MiB，已完成时只校验。无需下载整个 GGUF。

```powershell
tools/Build-Qwen4Dx.cmd general
node aios-inference-lab/iq3.cjs fetch
if ($LASTEXITCODE) { throw 'IQ3 weights failed verification' }
$env:AIOS_QWEN4_EXE='output/aios-lab/release/aios-lab.exe'
$env:AIOS_CPU_WEIGHTS='q8'
$env:AIOS_CPU_RESIDUAL_DIR='off'
$env:AIOS_CPU_JOINT='1'
$env:AIOS_CPU_WAVE='1'
$env:AIOS_CPU_HEADER='1'
$env:AIOS_Q4_PRELOAD='off'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_Q4_THREADS='10'
$env:AIOS_QWEN4_PREFILL='chunked'
$env:AIOS_LAB_Q8_DX12='head'
$env:AIOS_LAB_IQ3_37='models'
try { node tools/qwen4-cpu.cjs '简述彩虹的成因。' 64 96 }
finally { Remove-Item Env:AIOS_LAB_IQ3_37 }
```

确认日志出现 `GSQ IQ3_XXS routed experts layer=37`。详见[权重核验](../docs/benchmark/records/lab-iq3-01/README.md)和[逐题比较](../docs/benchmark/inference-sets/records/0087-iq3/README.md)。

### 全 Q8 主干投影与 CPU/GPU 重叠

[0090 串行对照、验证脚本与原始日志](../docs/benchmark/inference-sets/records/0090-q8-pipeline/README.md)。仅对 Qwen4-35B-A3B 全 Q8、联合验证、DX12 head 模式实测。保留默认设置。使用 tools/Build-Qwen4Dx.cmd general 配套编译 EXE 与 DLL。在仓库根目录用以下 PowerShell 环境复现单路候选，假定 Q8 主模型、MTP 权重与校验档案已准备好，环境里没有其它实验开关。

```powershell
$env:AIOS_QWEN4_EXE='output/aios-lab/release/aios-lab.exe'
$env:AIOS_CPU_WEIGHTS='q8'
$env:AIOS_CPU_JOINT='1'
$env:AIOS_CPU_HEADER='1'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_Q4_THREADS='10'
$env:AIOS_QWEN4_PREFILL='chunked'
$env:AIOS_Q4_PRELOAD='off'
$env:AIOS_CPU_WAVE='1'
$env:AIOS_Q4_GPU_HEAD='0'
$env:AIOS_Q4_DX12='off'
$env:AIOS_CPU_RESIDUAL_DIR='off'
$env:AIOS_CPU_Q8_MMAP='0'
$env:AIOS_CPU_VECTOR_TOP='0'
$env:AIOS_LAB_Q8_DX12='head'
$env:AIOS_LAB_KV='fp32'
$env:AIOS_LAB_HOT_PROFILE='docs/benchmark/inference-sets/records/0066-q8-hot/routes.tsv'
$env:AIOS_LAB_HOT_K='39'
$env:AIOS_LAB_Q8_DENSE='1'
$env:AIOS_LAB_Q8_ASYNC='1'
$env:AIOS_LAB_PHASE_STATS='1'
node tools/qwen4-cpu.cjs --set=docs/benchmark/inference-sets/0090-q8.tsv 16 96
```

确认日志含 matrices=41、hot_k=39、overlap=true。其它显存预算可选 HOT_K 的 auto 档；固定档超预算会拒绝加载。DENSE 只迁移 40 个大输入投影，ASYNC 让 CPU 并行计算其余输入投影。关闭时先将 ASYNC 改为 0，再将 DENSE 改为 0。AIOS_LAB_Q8_CHAIN 为热点单提交近似实验，存在输出差异。AIOS_LAB_Q8_GLOBAL 为启动时显存分配与运行时 CPU 配额实验。两者均不建议随上述候选开启。

### 八路冷专家调度与八位置验证

[0091 结果与日志](../docs/benchmark/inference-sets/records/0091-q8-verify/README.md)。在上述 K39 环境中，如需离线八路吞吐，改用以下配置。此次 32 题正反两轮合计 20.98 → 22.84 token/s，四路收益随顺序变化，均未改默认。

```powershell
$env:AIOS_CPU_WAVE='8'
$env:AIOS_Q4_THREADS='12'
$env:AIOS_LAB_COLD_FUSE='decode'
$env:AIOS_LAB_MOE_STATS='1'
$env:AIOS_LAB_CORE_STATS='1'
node tools/qwen4-cpu.cjs --set=docs/benchmark/inference-sets/0091-verify8.tsv 16 96
```

AIOS_LAB_VERIFY8=1 仅用于单流成本诊断，须另设 AIOS_CPU_WAVE=1、AIOS_CPU_WAVE_DEPTH=7。此开关让现有 MTP 忽略置信度门槛，仍检查 EOS、输出上限和全部主模型预测。仅计 verify8 日志中 step 大于零且 width 等于 8 的完整块，post_ns 含 rollback_ns。正常生成保持 VERIFY8 关闭并用 auto 深度。

### 运行中选择单路或并发策略

从仓库根目录执行。需要重新构建配套 Lab EXE 与 DLL，准备好上节的 Q8 主模型、MTP 和 0066 路由档案。Windows 主机，Qwen4-35B-A3B 全 Q8 联合验证和 DX12 热点路径。[0092 证据与复现](../docs/benchmark/inference-sets/records/0092-q8-auto/README.md)

```powershell
tools/Build-Qwen4Dx.cmd general
node aios-inference-lab/q8-auto.cjs --limit=64
```

每行一个独立问题。输出 JSON 中的 id 为请求顺序，text 为回答。默认仅合并本轮事件循环已到达的行，不设定时等待，最多 8 条，凑满立即发送。批次按顺序执行，整批完成后输出。命令先发出已收集的请求，再改变后续批次。输入 /exit 会排空已提交的请求后退出。

| 运行时输入 | 效果 |
| --- | --- |
| `/auto` | 根据新批次实际路数选档。默认不足 8 路走低延迟，满 8 路走吞吐 |
| `/latency` | 强制低延迟档，默认 10 线程，关闭冷专家读完即算 |
| `/throughput` | 强制吞吐档，默认 12 线程，首字后启用读完即算 |
| `/wide-at 4` | 修改自动选择吞吐档的最少路数，可设 2 到 8 |
| `/wait 5` | 定时收集 5 ms，可设 0 到 1000，0 表示立即单发，Windows 实际等待可能更长 |
| `/wait auto` | 恢复默认的同一轮事件循环合并 |

手动单项设置优先于档位。启动前可用 `AIOS_Q4_THREADS` 固定线程数，`AIOS_LAB_COLD_FUSE` 设为 1 强制全程开启、decode 只在首字后开启、0 强制关闭。不设的项按档位选择。运行时 /auto 只恢复自动选档，不取消环境变量锁定。恢复所有自动项可在新终端启动，或先在 PowerShell 移除这两个环境变量。切换不改变模型、量化、权重缓存或验证阈值。MTP 默认使用 auto 深度，VERIFY8 独立且默认关闭。

启动档位 `AIOS_LAB_Q8_POLICY` 接受 auto、latency、throughput，默认 auto。阈值 `AIOS_LAB_WIDE_AT` 默认 8。`AIOS_LAB_BATCH_MS` 控制收集时间，`AIOS_CPU_WAVE` 限制每批最大请求数。自动选择的依据为 0091 本机测试，未逐一标定 2、3、5、6、7 路。批内活跃请求减少时不重建线程池。策略不承担在线抢占或取消。

新入口默认打开大投影与异步计算，按显存预算选热点槽数。亦可按上节固定 K39。较低层的 waves 入口仍支持原输入协议，在全 Q8 联合热点模式按实际批宽选线程与冷专家策略。用 `--trace` 可查看实际 schedule、线程及命中统计；跟踪日志含输入 token 和回答。使用 `--set=docs/benchmark/inference-sets/0092-auto.tsv` 可离线重放各批，按第一列分批，可选第八列指定批次档位。

### 0093 全 Q8 专家和草稿实验

[逐项对照、命令与原始日志](../docs/benchmark/inference-sets/records/0093-q8-experts/README.md)。以下开关默认均为 0，仅用于 Lab 的全 Q8、联合验证、DX12 head 和热点档案组合，关闭 mmap 和分阶段缓存。在上述 K39 环境中按需设置后重新启动。三项都保留主模型的路由、逐位置验证及拒绝回滚。

| 环境变量 | 可选值与范围 |
| --- | --- |
| `AIOS_LAB_QUAD_HITS` | `1` 对首字后 CPU 缓存命中、只处理一或两个位置的子批使用 AVX-512 VNNI Q16 四行投影，复用门控缓冲。`verify` 额外运行原投影并逐位断言。与 PAIR_HITS 互斥。 |
| `AIOS_LAB_ADAPT_DEPTH` | `1` 按单路每次验证的实际提交成本和接受长度调整草稿上限（1–4）。仍保留置信度筛选，`AIOS_CPU_WAVE_DEPTH` 的具体数值优先。多路批次沿用原策略。 |
| `AIOS_LAB_DRAFT_PREFETCH` | `1` 当仅剩一条活跃请求且有 1–4 个草稿时，用第一条草稿位置的注意力前状态估算专家，每层只从得分前二中预读一个未缓存专家。与 Q8_LOOKAHEAD 互斥。 |

跟踪日志中的 `caps` 是各个深度上限的使用次数，实际生成的候选数还受置信度和剩余长度限制。`useful` 表示预读的专家出现在本轮真实路由中，包含随后回滚的位置。

### 0095 线性注意力 QKV 与 Z 共同派发

[测试报告和原始数据](../docs/benchmark/inference-sets/records/0095-q8-split/README.md)。用 `tools/Build-Qwen4Dx.cmd general` 构建配套 EXE 和 DLL。仅在 Lab 全 Q8 联合模式、DX12 head、`AIOS_LAB_Q8_DENSE=1` 和 `AIOS_LAB_Q8_ASYNC=1` 下使用。通过 `AIOS_LAB_Q8_Z_SPLIT` 启动时配置。

| 值 | 执行分工 |
| --- | --- |
| `0` 或省略 | 既有异步主干，GPU 算 QKV，CPU 算全部 Z 与 A/B。 |
| `1` | 每个线性注意力层都将 QKV 和 Z 前 1536 行一起派发，CPU 并行计算余下 2560 行及 A/B。 |
| `auto` | 按一次验证或预填充的位置数 1–16 分别记录时间，在上述两种分工中选择。 |

两种启用方式都额外使用约 101.25 MiB GPU 权重。固定 K 可能因剩余预算不足加载失败，K=auto 可能降低专家槽数。自动选择只改变派发的行数，显存占用保持不变。原有分工和融合分工都保留 GPU 上的 QKV。切换不改变模型精度或 MTP 深度。

`z_width` 按位置数报告两种策略的次数、平滑耗时和首选策略变更次数。`z_auto` 汇总 CPU 独立算 Z 和分担 Z 的次数。`AIOS_DX_VERIFY=1` 另用 CPU 逐位核对完整 Z，`z_checked` 为检查的标量数。验证耗时不计为性能成绩。

### DFlash2 输入探针

[独立构建和验证](../docs/benchmark/inference-sets/records/0095-q8-split/draft.md)包含公开 BF16 权重的 SHA-256、预期形状、主模型五层输入采集和离线 fc 投影。`dflash-probe` 为诊断功能，默认不编入。只有在诊断构建中显式指定 `AIOS_LAB_DFLASH_CAPTURE` 才保存首个单路预填充块，文件含模型输入特征，请使用测试数据与新文件名。常规生成仍使用 MTP。

[0096 回退记录](../docs/benchmark/inference-sets/records/0096-dflash2/rollback.md)记录了独立草稿实验的性能损失。在线 DFlash2 路径和切换开关均已移除。

### 全 Q8 的 MTP、专家缓存与 GPU 共享专家

[0097 逐项对照与复核](../docs/benchmark/inference-sets/records/0097-q8-mtp/README.md)适用于 Qwen4-35B-A3B 全 Q8，使用 `tools/Build-Qwen4Dx.cmd general` 生成配套 EXE 和 DLL。原有 CPU、CUDA 和其他模型入口不变。

在仓库根目录的 PowerShell 中运行常规入口。它沿用可用显存自动选热点数量、按批选择线程及冷读策略的机制。标准全 Q8 缓冲读取时，默认合批 MTP 并根据启动时可用内存分配 CPU 专家槽。显式设置优先。

```powershell
node aios-inference-lab/q8-auto.cjs --limit=128
```

要使用 0097 表格中的三项组合，当前窗口额外设置以下两项。仅当 DX12 可用预算足够装下 39 槽时使用固定 K39。

```powershell
$env:AIOS_LAB_HOT_K='39'
$env:AIOS_LAB_Q8_SHARED='1'
node aios-inference-lab/q8-auto.cjs --limit=128
```

| 参数 | 功能和限制 |
| --- | --- |
| `AIOS_LAB_MTP_BATCH=1` | 四个隐藏分支合批，已知词元仅写入草稿 KV。0 恢复原算法，verify 逐值校验，不用于测速。 |
| `AIOS_LAB_Q8_SLOTS=auto` | 启动时按物理内存预算调整，标准 96 槽最多扩至 108，预算不足时减少。预算检查预留 7 GiB 给其他分配，不保证运行中始终剩余 7 GiB。也可手工指定 8–144，仍检查预算。手工内存限额、分层和阶段缓存等实验不自动扩槽。 |
| `AIOS_LAB_Q8_SHARED=1` | 固定 K39 中 38 个路由热点加 1 个共享专家。CPU 同时处理其它路由专家，保持原加权顺序。需要独立热点队列，不能与链式近似、全局重排或分阶段保护同开。默认关。 |

在同一终端手动恢复原 MTP 和 96 槽可以分别设为 `AIOS_LAB_MTP_BATCH=0`、`AIOS_LAB_Q8_SLOTS=96`、`AIOS_LAB_Q8_SHARED=0`、`AIOS_LAB_HOT_K=auto`。直接调用 Lab 可执行文件时不通过 JS 入口，三项新策略均需手动启用。进程结束时检查 `mtp_batch`、`kv_only`、`shared_vectors`，启动时检查 `requested_slots` 和 `hot_k`。

### 0098 的实验入口和后续版本

当前工作区包含 [0098 的紧凑布局、共享并行与双缓冲](../docs/benchmark/inference-sets/records/0098-q8-layout/README.md)。[0099 的收尾调度及分步计时](../docs/benchmark/inference-sets/records/0099-q8-tail/README.md)、[0100 的按层配额](../docs/benchmark/inference-sets/records/0100-q8-slots/README.md) 及 [0101 的修正](../docs/benchmark/inference-sets/records/0101-q8-strip/confirm/README.md)仅在相应历史记录内查阅。
