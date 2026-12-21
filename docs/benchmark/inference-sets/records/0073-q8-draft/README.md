# 0073 全 Q8 草稿复用主词表

**保留实验开关，默认关闭。** 0072 首轮原方式草稿约 4.79 ms/生成 token。单独验证 GPU 计算 MTP 候选词分数。保持原 CPU 打包、候选顺序、量化步长、分块整数点积与 FP32 累加顺序，模型和主词表不变。先四题逐位复算，再以独立新题 ABBA 对照。预先约定仅在逐位验算和输出一致且两方向均提速时考虑扩大验证。

## 全 Q8 单路结果

同一台 Ryzen 9 8945HX、32 GB、RTX 5070 Laptop 8 GB，Windows CPU＋GPU 混合。两侧主词表和热点均在 GPU。每轮同序 32 题，输入 26 至 48 token，每题输出 16 token 均因上限停止。每轮 512 个输出 token，去除首字后的 480 个计入生成速度。所有轮次输入、输出 token、停止原因、草稿提议与采纳数一致。两轮每侧共 960 个计分 token，速度按总量除以总解码秒数计算。详见[逐题记录](round4.json)与[合并结果](summary.json)。

| 只切换草稿投影 | 生成 token/s | 草稿阶段 ms/生成 token | 进程 CPU 秒 | 墙钟秒 |
|---|---:|---:|---:|---:|
| [CPU 1](q8-k42s96-mixed-off1.txt) | 14.10 | 4.89 | 419.17 | 82.21 |
| [GPU 1](q8-k42ds96-mixed-gpu1.txt) | 14.36 | 3.94 | 410.69 | 80.79 |
| [GPU 2](q8-k42ds96-mixed-gpu2.txt) | 14.31 | 3.96 | 412.52 | 81.99 |
| [CPU 2](q8-k42s96-mixed-off2.txt) | 14.46 | 4.86 | 405.86 | 80.56 |

草稿阶段 4.878→3.946 ms，耗时下降 19.10%。每轮实际投影 457 次。整机生成 14.278→14.335 token/s（+0.40%），正向 +1.82%（20/32 题更快）、反向 −1.01%（16/32 题更快）。扣除草稿的其余生成耗时为 65.16→65.81 ms，抵消大部分收益。MoE 计时为 29.48→30.16 ms，冷专家等待为 9.18→9.61 ms。计时项有嵌套，无法据此认定变化是 GPU 争用造成。

| 两轮合并 | CPU 草稿投影 | GPU 草稿投影 |
|---|---:|---:|
| 含输入 / 含启动 token/s | 7.274 / 6.291 | 7.240 / 6.291 |
| 首字 P50 / P95 秒 | 1.111 / 2.042 | 1.125 / 1.988 |
| 生成步间隔 P95 ms | 215.72 | 217.58 |
| CPU 折算 / 整卡利用率 | 15.84% / 7.64% | 15.80% / 7.78% |
| 进程峰值 GiB / 整卡显存峰值 MiB | 15.66 / 6282 | 15.66 / 6424 |

CPU 使用进程累计时间除以含启动墙钟时间与 32 个逻辑处理器数。整卡使用同名 CSV 每 500 ms 的有效读数，功率异常不比较能效。首个请求包含在统计中。MTP 每步可输出多 token，步间隔不等同于逐 token 间隔。

含输入吞吐下降 0.48%，含启动基本持平。未通过双向提速条件，未达到 15 或 20 token/s。未测此开关对长答、并发、长上下文、隔离工作区、其他精度或来宾的影响，逐 token 等价不代替问答质量验收。下轮优先细分单 token 约 30 ms 的 MoE 耗时，区分 CPU 已缓存专家计算、读取等待和 GPU 同步。草稿侧在减少回读或能与其他工作重叠后再测。

## 实现和等价性

2026-12-20，dev 9337812 工作区，独立引擎。CPU 冻结版本 dc99050。原生 Rust 调用自研 D3D12 计算着色器，在已上传的 248,320 行 Q8 主词表中直接寻址 [0, 16384) 和 [95000, 119576)，不再上传一份草稿权重。保持 CPU 端候选顺序及次高分处理，回读 40,960 个 FP32 分数（160 KiB）。CPU 侧仍保留 PackedHead，用于对照验证及候选 ID 映射。GPU 投影仅对全 Q8、联合验证、DX12 主词表开启的路径生效。CPU 仍计算部分专家与模型主干。

- [构建](build.txt)与[测试](test.txt)使用 native release，92 通过、0 失败、6 忽略，新增量化舍入和边界测试。原有 submitted_tokens 未使用警告。[静态依赖](dependents.txt)包含 D3D12 和 DXGI，未发现 CUDA 或第三方推理引擎。未单独采集动态模块。
- [历史四题](../0068-q8-cold/quick.tsv)开启 AIOS_DX_VERIFY=1，逐位复算 [58 次草稿投影](q8-v42ds96-quick-verify.txt)，共 2,375,680 个分数。73 次主词表共 18,127,360 个分数和 89,687,040 个热点计算结果也通过。输入、64 个输出 token 和停止原因与 [0068 原记录](../0068-q8-cold/q8-v42fs96-quick-a.txt)一致。[核对脚本](smoke.cjs)及[统计](q8-v42ds96-quick-verify.json)。验证耗时不计分。
- [冻结清单](freeze.csv)含模型清单、分词器、启动器、程序、后端和源码摘要。[还原补丁](restore-72.patch)供在单独副本还原 0072，按[六个原文件摘要](restore-72.sha256)核对。不要在有其他修改的工作目录应用。
- 程序冻结后以 draft73 出题。[首次失败](generate.txt)为英文编程简题耗尽，留存[原生成器](generator-before.cjs.txt)。仅当该组无可用题时补入六道新问题。[新生成器摘要](generator2.csv)，[同种子重试](generate2.txt)得到[原题](../../0073-draft73.tsv)。核对历史重复后固定[实际输入](mixed.tsv)。32 个场景包含中英文和不同长度的输入，本次仅测单路短输出，统一上限 16。

## 复现

[启动器](run.cjs)清空继承的 AIOS 变量。全 Q8_0、10 线程、96 槽、每层 42 个热点、FP32 KV、Q16 VNNI、Q8 MTP 自动深度、分块预填充、公共头 16。关闭冷专家回调、轮询、预读、预加载、混合精度、主专家映射和旧 GPU 入口。独立程序只切换 AIOS_LAB_Q8_DRAFT=0/1，测速 AIOS_DX_VERIFY=0。每轮独立启动，保留操作系统文件缓存。具体配置见日志首行。[检查器](check.cjs)核对实际调用与输出，[汇总脚本](summary.cjs)从原始日志重新验算。

原始出题命令为 `node tools/New-InferenceSet.cjs draft73`，复跑直接使用已存题集。为保留首次日志，将本目录五个 cjs 放同层空目录后修改下方目录名。原目录可只执行最后一行回放。

```powershell
$d='docs/benchmark/inference-sets/records/0073-q8-draft'
.\tools\Build-Qwen4Dx.cmd draft
if ($LASTEXITCODE) { throw 'build failed' }
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --manifest-path aios-inference-lab/Cargo.toml --target-dir output/35-lab-draft --release --offline --locked
if ($LASTEXITCODE) { throw 'tests failed' }
node "$d/smoke.cjs"
if ($LASTEXITCODE) { throw 'verification failed' }
node "$d/suite.cjs"
if ($LASTEXITCODE) { throw 'suite failed' }
node "$d/summary.cjs"
```
