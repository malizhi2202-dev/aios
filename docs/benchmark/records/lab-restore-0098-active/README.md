# 工作区恢复到 0098 mix

用户指定的 18.88、20.55、26.49、28.98 token/s 对应 [0098 三项组合](../../inference-sets/records/0098-q8-layout/README.md) 的首次正反两轮。恢复原源码、开关与独立重编产物。

## 恢复结果

2026-12-22，`codex/aios-inference-lab`，基于 d55cf4a 的未提交工作区。根据用户明确给出的四档成绩，最终选择 [0098 原清单](../../inference-sets/records/0098-q8-layout/freeze.sha256)。它与按时间找到的 [0101-C4FIX](../lab-restore-0101/README.md) 是不同的版本。用 [切换脚本](switch.ps1) 先核对 0101 的 37 项，再切回 0098 的 mod.rs、model.rs、waves.rs、waves/joint.rs，把 0099 新增的 waves/tail.rs 移到备份。已恢复工作区构建目录和生成源码。所有备份都在本机 output 下，切换脚本有前置版本保护，仅留作过程记录。

- 原 30 项源码及 3 项构建文件逐字节匹配。恢复包 36 项、生成目录的 26 项本地和 36 项共享 Rust 文件核对通过。5 个着色器均在 DLL 内。[校验脚本](verify.cjs)及[完整摘要](verified.json)。
- 未找回历史 EXE 和 DLL。使用 [0098 核验源码的独立重编版](../lab-q8-restore-0097-0098/README.md)，原 EXE 摘要开头 e56255e3，重编版 d5ef4010。原 DLL 开头 a8507659，重编版 d1ff7ab3。原始构建依赖记录保留编译时的独立路径。推理实际使用工作区 output/aios-lab/release 下的原样副本。
- 根据后续清理要求，删除旧 0097 和 0101 本机备份，保留实验记录与 [0098 还原包](release/README.md)。原 CPU、CUDA、CUDA 混合引擎和权重未动。

## 真实工作区复测

Ryzen 9 8945HX、32 GB 内存、RTX 5070 Laptop 8 GB，Windows 自研 Lab DX12，全 Q8、Q16 激活、FP32 KV、MTP 合批，异步稠密投影。固定 GPU 热专家 K42 和每层 104 个 CPU 槽。三项开关为 AIOS_LAB_Q8_COMPACT、AIOS_LAB_Q8_TOGETHER、AIOS_LAB_Q8_SWAP，值均为 1。1/2/4 路用 10 线程，8 路用 12 线程、生成时冷读融合。各档按 1→2→4→8 顺序独立进程串行执行，未清系统文件缓存。

[原始历史值](../../inference-sets/records/0098-q8-layout/README.md)按各两轮合并。本次仅单轮回归，不重新比较三项算法的因果收益。速度为首字后总提交词元数除以总生成时间，单位 token/s。首字 P95 单位秒。两路栏从未舍入数值直接取三位小数。

| 路数及原始日志 | 历史对照 | 历史 mix | 本次 mix | 距历史 mix | 首字 P95 历史→本次 | 请求数 | 共享批次 / 交换数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1](active1.txt) | 17.68 | 18.88 | 16.293 | −13.70% | 2.09→3.01 | 34 | 5716 / 8940 |
| [2](active2.txt) | 21.36 | 20.55 | 20.005 | −2.64% | 5.44→6.07 | 32 | 1026 / 4500 |
| [4](active4.txt) | 24.61 | 26.49 | 24.913 | −5.96% | 7.63→7.63 | 32 | 370 / 4260 |
| [8](active8.txt) | 26.35 | 28.98 | 28.689 | −0.99% | 9.66→10.04 | 32 | 0 / 4140 |

130 条原题的输入、输出词元、长度、停止原因、实际分组、MTP 接受和尝试、冷读未命中与融合次数、共享并行及状态交换计数与 0098 一致。八路开关虽开，共享并行实际为 0 批，与原记录相同。两路原组合相对当轮对照下降 3.81%，按用户指定保留原始行为。历史整组参照 0097 为 18.92/23.05/26.78/27.88，题集不同，未拼接两版成绩。

[逐档计数](metrics.json)中单路 PLE 阶段 0.72→3.14 ms/token，生成冷读等待 5.12→5.79 ms/token。两项仅解释部分时间差。四档本次吞吐均未达到原记录，不能据此断定具体原因。未开展新算法、其他精度或其他模型测试。

## 使用与核验

[历史入口](../../../../tools/qwen4-history.cjs)增加 `--workspace`，校验 36 项文件和重编 EXE、DLL 后运行工作区程序。未带该参数时优先选择本机的独立 0098 重编版，若没有则使用工作区。直接运行 `q8-auto.cjs` 仍按原版自动配置，三项实验开关默认关闭。交互的 wave 是上限，固定并发复现请用 replay。重新编译后如果程序摘要变化，该严格入口会拒绝运行，需重新核验。当前版本不需要重编。

```powershell
node tools/qwen4-history.cjs 0098 --workspace --check
node tools/qwen4-history.cjs 0098 --workspace --wave=1 --trace
node tools/qwen4-history.cjs 0098 --workspace --wave=8 --replay
```

首次记录命令为 `node docs/benchmark/records/lab-restore-0098-active/replay.cjs`，拒绝覆盖日志。使用下列命令只读复核。每档同名 CSV 为 500 ms 整卡采样，TXT 首行含模型文件清单摘要、原题、命令与配置。

```powershell
$d='docs/benchmark/records/lab-restore-0098-active'
node $d/verify.cjs
node $d/replay.cjs --check
node $d/compare.cjs
node tools/qwen4-q8-reference.cjs 0098-q8-layout base mix
node tools/experiments.cjs --check
```
