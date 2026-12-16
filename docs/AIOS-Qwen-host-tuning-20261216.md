# Windows 单设备逐项优化 · 2026-12-16

以[上轮 Windows 串行复测](AIOS-Qwen-host-20261216.md)的 release 可执行文件为起点。主机为 Ryzen 9 8945HX 和 RTX 5070 Laptop，GPU Packed、GPU Tensor、CPU 依次独立运行。未更换权重、采样方法、KV 精度或回答上限。每个候选和上一保留版使用同一后端。不同后端的数值路径仍有差别，不能跨后端认定质量相等。

## 保留的改动

| 后端 | 实现 | 逐项对照 |
|---|---|---|
| Packed | [GPU 完成输出层归一化和选取](../aios-inference/src/host/resident.rs#L760)，模拟 CPU 的 [AVX2 求和顺序](../aios-inference/src/host/resident.cu#L812)。仅回传选中 token，输入嵌入仍来自主机 | 两次交替测试合并后，天空题 111.65 → 112.95 tok/s，摘要 87.44 → 92.37，8 路合计 324.32 → 329.24。两次单独比较的三个吞吐中位数也均上升。每次前向去掉每个输入位置 10 KiB 的隐藏态下载和每个选中位置 10 KiB 的上传 |
| Tensor | [ask 控制台](../aios-inference/examples/ask.rs#L51)使用设备 KV，保留 8 路的小型索引表。[构造时检查容量](../aios-inference/src/service.rs#L393) | 去掉 144 MiB 主机 KV 数组。进程私有内存峰值采样中位数 3319.93 → 3172.70 MiB，工作集峰值 2557.79 → 2557.67 MiB。四个常规请求的总耗时中位数均为 1.544 秒，首字中位数均为 12.9 ms。没有据此认定显存或物理内存下降同样幅度 |
| CPU | [64 位置预填充且 8 路满载](../aios-inference/src/service.rs#L624)时提前完成短输入，避免增加额外前向。保留原单路、2 路和 4 路行为 | 反向复测的首字中位数 652.80 → 535.25 ms，下降 18.0%。每轮最晚首字的中位数 652.81 → 622.89 ms。吞吐 122.22 → 123.81 tok/s，间隔 P95 60.81 → 58.51 ms。CPU 原版首字波动较大 |

## 逐项决策

每一行的基线均为实验开始前保留的版本。更慢或收益不稳定的实验留在本机独立目录，未进入工作区引擎。表内为观察到的中位数变化，未做显著性推断。

| 实验与原始日志 | 实测依据 | 处理 |
|---|---|---|
| [P1 隐藏态常驻](../output/engine-opt-1216/p1a/results.log) · [反向复核](../output/engine-opt-1216/p1confirm/results.log) | 8 路吞吐两次分别提高 0.7%、1.1%，共 80 条候选输出一致 | 保留 |
| [P2 预填充扩到 16](../output/engine-opt-1216/p2/results.log) | 8 路前向 82 → 73，首字慢 4.9%，间隔 P95 增加 5.7% | 回退 |
| [P3 Q4 流式读权重](../output/engine-opt-1216/p3/results.log) | 8 路吞吐下降 1.1%，首字慢 1.5% | 回退 |
| [P4 四位置预测](../output/engine-opt-1216/p4/results.log) | 天空题前向 65 → 52，摘要吞吐下降 8.0%，间隔 P95 增加 49.0% | 回退 |
| [T1 重新分配空闲预测位](../output/engine-opt-1216/t1/results.log) | 4 路吞吐提高 1.0%，2 路下降 0.3% | 回退 |
| [T2 低并发扩大预测窗口](../output/engine-opt-1216/t2/results.log) | 完整四次启动的 2 路吞吐下降 9.0%，间隔 P95 增加 26.8% | 回退 |
| [T3 扩大 CUDA Graph 覆盖](../output/engine-opt-1216/t3/results.log) | 单路天空题对照的两次启动从约 166 降至 143 tok/s，候选中位数提高 7.6%，但 4 路下降 0.2%，整体收益不稳定 | 回退 |
| [T4 控制台移除主机 KV](../output/engine-opt-1216/t4/results.log) · [反向复核](../output/engine-opt-1216/t4/confirm.log) | 同时记录进程私有内存与工作集，8 次启动的 6 条问答文本均相同 | 保留 |
| [C1 Q6 合并 5 至 8 位置](../output/engine-opt-1216/c1/results.log) | 8 路吞吐下降 15.2%，间隔 P95 增加 37.7% | 回退 |
| [C2 提前完成短输入](../output/engine-opt-1216/c2/results.log) · [仅满载复测](../output/engine-opt-1216/c2full/results.log) | 4 路间隔 P95 增加 11.8%，8 路首字两次分别快 16.1%、18.0% | 仅保留满载 |
| [C3 四头共享 KV 转换](../output/engine-opt-1216/c3/results.log) · [小批次复测](../output/engine-opt-1216/c3small/results.log) | 8 路吞吐下降 1.3%，仅小批时单路两题分别下降 1.3%、2.4% | 回退 |
| [C4 复用宽预填充暂存区](../output/engine-opt-1216/c4/results.log) | 8 路首字快 3.9%，吞吐下降 1.8%，间隔 P95 增加 11.9% | 回退 |
| [C5 扩大小批线程限制范围](../output/engine-opt-1216/c5/results.log) | 将 4 位置投影限制到第一组核心，4 路吞吐下降 1.4%，首字慢 8.7% | 回退 |

## 最终组合复测

[先 Packed](../output/engine-opt-1216/final-packed/results.log)、[再 Tensor](../output/engine-opt-1216/final-tensor/results.log)、[最后 CPU](../output/engine-opt-1216/final-cpu/results.log)。每组先起点 A、再最终版 B，进程先后退出，两次 GPU 组后均确认显存已用 0 MiB。每个负载预热一次，正式 3 轮，以下为 A → B。单路两道题独立计时。

| 后端 | 负载 | 全程吞吐 tok/s | 首字 ms | 输出间隔 P95 ms |
|---|---|---:|---:|---:|
| Packed | 天空 | 94.003 → 111.159 | 54.475 → 39.237 | 10.146 → 8.615 |
| Packed | 摘要 | 75.32 → 95.282 | 92.757 → 59.682 | 9.895 → 8.589 |
| Packed | 2 路 | 123.783 → 166.706 | 114.957 → 76.761 | 13.361 → 9.986 |
| Packed | 4 路 | 195.987 → 274.209 | 235.706 → 156.428 | 20.457 → 14.479 |
| Packed | 8 路 | 301.828 → 327.889 | 371.586 → 299.285 | 22 → 19.766 |
| Tensor | 天空 | 166.087 → 166.181 | 8.992 → 9.026 | 8.639 → 8.619 |
| Tensor | 摘要 | 169.371 → 168.397 | 12.361 → 13.745 | 8.552 → 8.496 |
| Tensor | 2 路 | 283.481 → 286.799 | 13.622 → 13.4 | 9.122 → 8.95 |
| Tensor | 4 路 | 454.753 → 459.123 | 19.011 → 18.218 | 9.225 → 9.16 |
| Tensor | 8 路 | 820.404 → 830.901 | 31.409 → 30.95 | 9.469 → 9.432 |
| CPU | 天空 | 26.541 → 26.912 | 84.082 → 86.968 | 54.969 → 52.224 |
| CPU | 摘要 | 21.282 → 23.061 | 146.561 → 125.752 | 55.882 → 49.501 |
| CPU | 2 路 | 38.264 → 37.767 | 146.496 → 146.924 | 49.64 → 50.301 |
| CPU | 4 路 | 70.238 → 70.831 | 308.082 → 308.443 | 51.94 → 50.735 |
| CPU | 8 路 | 125.036 → 127.632 | 590.926 → 508.398 | 59.046 → 54.258 |

CPU 8 路的中位首字缩短 14.0%，最晚首字 590.93 → 589.58 ms，吞吐提高 2.1%。前向仍为 66 次。Packed 首轮起点偏慢，不能把这一次顺序对照的大幅提高都归因于代码，收益判断采用上面的双向实验。Tensor 控制台的改动未用于 report，CPU 8 路的调度条件也没有作用于 1、2、4 路。

对初次组合测试中的两处下降另做 B → A 反向复测。[Tensor 摘要首字](../output/engine-opt-1216/reverse-tensor/results.log)按 A → B 列为 13.205 → 12.879 ms，[CPU 2 路吞吐](../output/engine-opt-1216/reverse-cpu/results.log)为 37.845 → 38.561 tok/s。这两处下降均未稳定复现。未锁定时钟和功耗，不把小幅波动解释为必然收益。

逐项 1,192、最终 288、反向补测 36，合计 1,516 条正式输出（含重复和对照），均与[各自后端的历史 token 序列](benchmark/results.json)逐条一致，投影计数未发现跨设备混算。T4 控制台文本比较和专项单测另计。

## 如何核对

- 以 Windows 原生 release 和 `-C target-cpu=native` 构建，模型为 Qwen3-4B-Instruct-2507 Q4_K_M，SHA-256 为 `3605803B982CB64AEAD44F6C1B2AE36E3ACDB41D8E46C8A94C6533BC4C67E597`。本轮起点 report.exe 为 `A9296824A635BD29F8ECEC630537BB9944C4BD9D26EAE2B928691AD3AA5A9886`，已含上轮 Packed 打包复用和 CUDA Graph。最终版 report.exe 为 `8911C0F163F40B2780866FD6F8F8A777653A80548F997A410D21871497D28C68`。[其他构建散列](../output/engine-opt-1216/verified-hashes.log)。
- [逐项对照脚本](../output/engine-opt-1216/compare.ps1)用 A 表示上一保留版，B 表示候选。按 ABBA 或 BAAB 依次启动，每种并发度预热一次，每次启动正式跑 2 或 3 轮，原始日志逐次标记顺序、参数和时刻。独立进程加载权重，正式计时从提交请求至最后一次服务返回，不包含加载。每请求上限 64 token，贪心输出。单路第二题是摘要，多路第二题换成树叶变黄。CPU 使用 12 个投影线程、小批上限 8、调用者绑核、VNNI 重排、FP16 KV 和预测窗口 3。GPU 两版使用默认 FP32 KV。
- 逐项先看对应负载全程吞吐、首字中位数和输出间隔 P95。配对中有退步、结果随顺序反转或输出变化时，撤回或缩小范围重新对照。全程吞吐为总输出数除以批耗时。每轮首字先取请求中位数，间隔按各请求相邻 token 时间差汇总后取第 95 百分位，再分别取所有正式轮的中位数。[汇总](../output/engine-opt-1216/summary.json)中键 0、1 分别表示两道单路题，2、4、8 表示并发度。
- T4 使用 [ask 控制台](../output/engine-opt-1216/console.ps1) 和 [反向复测](../output/engine-opt-1216/confirm-console.ps1)。排除第一条预热和最后一条重复问题后，对每次启动的中间 4 题求时长之和，取 4 次启动的中位数。进程私有内存每 50 ms 取样，不能当作显存或实际物理内存。服务基准 report 继续使用原来的服务状态，以便与历史日志对照。
- [复验脚本](../output/engine-opt-1216/verify.ps1)在最终工作区构建。[无默认特性](../output/engine-opt-1216/no-default.log) 34 项通过，[host 全目标](../output/engine-opt-1216/host-all.log) 63 项通过、23 项默认忽略。另选 3 项依次加载模型实测，均通过。[Packed 输出层](../output/engine-opt-1216/packed_head_matches_host_activation_bits.log)对比 1 至 8 个位置的 92,160 个浮点值位模式，[Tensor](../output/engine-opt-1216/console_and_tensor_service_share_cold_forecasts.log)对照三种状态布局的 token 序列和预测计数，[CPU](../output/engine-opt-1216/cpu_parallel_mixed_questions_match_single_thread.log)的 8 路 112 个 token 与逐题单线程一致。其余 20 项忽略测试未运行。
- 日志、独立实验副本和脚本保存在本机 `output/engine-opt-1216/`。在仓库根目录运行 `node output/engine-opt-1216/evaluate.cjs` 可重新检查每条正式输出和投影设备。未覆盖长短流量混入、长上下文、其他硬件、功耗、VMware 来宾及系统镜像。不从本轮数据推算其他引擎的速度。
