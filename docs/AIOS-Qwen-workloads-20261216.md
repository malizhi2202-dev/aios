# Windows 多场景推理优化 · 2026-12-16

本轮起点为 [上轮保留版](AIOS-Qwen-host-tuning-20261216.md)。模型、权重、KV 精度、输出上限规则和贪心选择均保持不变。实测在 Windows 的 Ryzen 9 8945HX、RTX 5070 Laptop 上完成。未改虚拟机、启动镜像或模型文件。

## 结论

- **Packed** 使用设备 KV 的小表服务，移除 144 MiB 闲置主机 KV 数组。将三个固定聊天模板 token 的 KV 放在私有页之外，首次前向只计算一次，后续请求直接引用。首批 6–8 路时，第一轮剩余的 5 个位置按序分配，其余请求下一轮开始计算私有内容。除模板之外的前缀仍需匹配工作区、父页和完整 token。预算余量不足 1 MiB 时保留原模板计算路径。
- **Tensor** 已有模板复用。共享服务接口有修改，计算策略和精度未变。原题倒序复测未复现初次吞吐降幅。
- **CPU** 试验了更小的唤醒组，单路吞吐退步，已恢复原线程池。现有重排、绑核、SIMD 和预测策略保留。

## 最终构建与本轮起点对照

三个后端依次串行，均为 BAAB。Packed 每次启动正式两轮，Tensor 和 CPU 各一轮。每套 32 条新题，最后的额外重复请求未混入下表。表内为每轮结果的中位数，不能跨题集比较各后端的倍率。时延单位为毫秒。

| 后端 | 总吞吐 tok/s | 首字中位数 | 首字 P95 | 输出间隔 P95 | 每轮总耗时 ms |
|---|---:|---:|---:|---:|---:|
| Packed | 187.50 → 193.63 | 223.57 → 175.37 | 555.77 → 513.51 | 18.83 → 18.85 | 6357.21 → 6156.32 |
| Tensor | 335.23 → 338.43 | 35.97 → 35.73 | 54.48 → 58.90 | 9.21 → 9.15 | 3678.14 → 3643.80 |
| CPU | 46.64 → 45.33 | 572.36 → 581.74 | 781.68 → 931.76 | 55.72 → 59.69 | 25538.42 → 26272.53 |

Packed 四种并发度的吞吐分别改善 2.48%、3.43%、5.06%、3.00%。首字中位数按短问分组从 192.18 降至 158.18 ms，较长问从 430.92 降至 386.09 ms。每轮输出 1,192 token，前向次数 542 → 530，实际计算位置 1,874 → 1,778。第一次 B 启动的第一轮只有 171.13 tok/s，已计入统计。输出间隔 P95 基本持平，未实现全指标提速。

Packed 进程私有内存峰值采样中位数 3,129.83 → 2,987.72 MiB，工作集峰值 2,561.96 → 2,562.35 MiB。设备 KV 301,989,888 → 302,874,624 字节，增加 864 KiB。没有据此推算物理内存节省量或整卡显存峰值。Tensor 新题吞吐波动约 1%，首字 P95 增加 8.1%，8 路吞吐下降 0.6%，不计为提速。

## 每项实验与原始证据

A 为当时保留版，B 只加入待测单项。前三套和第 5 套分别测试 Packed 内存、公共模板、调度和 CPU 唤醒。第 4 套检查共享逻辑对 Tensor 的影响。末三套比较本轮起点与重新编译的最终版。

| 新题 | 证据 | 实测与决定 |
|---|---|---|
| [0001](benchmark/inference-sets/0001-ba277c18bf8d9b77.tsv) | [内存首测](benchmark/inference-sets/records/0001-mem.txt) · [反序](benchmark/inference-sets/records/0001-mem2.txt) | 单独移除主机 KV。首测吞吐下降 1.71%，反序提高 0.05%，合并 184.79 → 184.30 tok/s，下降 0.26%。没有稳定的速度提升，按私有内存收益保留，最终组合再验 |
| [0002](benchmark/inference-sets/0002-256582ea215b8992.tsv) | [模板复用](benchmark/inference-sets/records/0002-prefix.txt) | 首字 233.97 → 189.78 ms，吞吐 182.83 → 188.39 tok/s，间隔 P95 18.87 → 19.03 ms。保留 |
| [0003](benchmark/inference-sets/0003-3684df75b675d9bd.tsv) | [分配剩余位置](benchmark/inference-sets/records/0003-spare.txt) | 8 路提高 1.65%，单路、2 路、4 路分别下降 0.22%、0.83%、0.61%。回退 |
| [0004](benchmark/inference-sets/0004-02d652fcbcd33974.tsv) | [Tensor 首测](benchmark/inference-sets/records/0004-tensor.txt) · [最终构建倒序](benchmark/inference-sets/records/0004-reverse-tensor.txt) | 首测 344.18 → 336.61 tok/s。重新构建后同题 335.05 → 335.21，首字 32.02 → 32.59 ms。每轮均为 392 次前向，3,435 个位置 |
| [0005](benchmark/inference-sets/0005-d7d1dc125d779289.tsv) | [CPU 小任务唤醒](benchmark/inference-sets/records/0005-workers.txt) | 首字快 4.19%，整套 50.12 → 48.55 tok/s，单路 23.26 → 20.13。回退 |
| [0006](benchmark/inference-sets/0006-6c4c51d0f02694ad.tsv) | [最终 Packed](benchmark/inference-sets/records/0006-final-packed.txt) | 上表第 1 行 |
| [0007](benchmark/inference-sets/0007-da9ad04f21423bbf.tsv) | [最终 Tensor](benchmark/inference-sets/records/0007-final-tensor.txt) | 上表第 2 行 |
| [0008](benchmark/inference-sets/0008-b32da74527cf2bb7.tsv) | [CPU 首测](benchmark/inference-sets/records/0008-final-cpu.txt) · [反序](benchmark/inference-sets/records/0008-reverse-cpu.txt) | 上表第 3 行显示首测。两次合并 47.11 → 46.36 tok/s，首字 534.46 → 563.63 ms。每轮均为 472 次前向和 2,290 个位置，不能用计算量解释测速差距 |
| 0008 | [调度拆分](benchmark/inference-sets/records/0008-isolated.txt) · [旧二进制重复运行](benchmark/inference-sets/records/0008-uniform.txt) | 将设备首批处理移出通用输入规划后吞吐仍下降 3.13%，放弃。随后一次增量构建误用相同二进制，摘要同为 `9CD0CE3A…`，不作为独立改动证据 |
| 0008 | [隔离重编译](benchmark/inference-sets/records/0008-matched.txt) | [重新编译](../output/engine-next-1216/matched.ps1)，两份测试入口的 SHA-256 均为 `592261F9DEEE71C561E2A1CA768F1E23022C5E248C0C286D70B873885EAA3B88`。吞吐 47.388 → 47.395 tok/s，首字 483.42 → 508.42 ms，间隔 P95 52.78 → 55.56 ms。未消除时延退步，CPU 保留上轮程序 |

CPU 调度实验已回退，源码中仍保留支持 Packed 的共享服务接口。相同入口的复测中，单路和 2 路吞吐分别高 1.21%、3.22%，4 路和 8 路分别低 1.09%、2.01%。测量不足以判定发生差异的具体原因。CPU 单独使用 [上轮未改动的控制台](../output/engine-opt-1216/verified-target/release/examples/ask.exe)，SHA-256 `C637F08641BA3DC7E36C3FC13C087DED157CC1DDC46C12641A7A61FF5BCC1982`。未替换已有安装。

## 可复现性与边界

- [运行说明和数据格式](benchmark/inference-sets/README.md) · [工作区规则](../.agents/skills/aios-inference/SKILL.md) · [本机验证脚本](../output/engine-next-1216/verify.ps1) · [最终串行运行脚本](../output/engine-next-1216/final.ps1)。原始日志首部含题集、基线和候选程序 SHA-256。所有实验基于同一 GGUF。前五套使用 v1，0006 使用 v2，0007 和 0008 使用 v3。每套均在独立目录按历史顺序重建并核对 SHA-256，相同种子重复写入被拒绝。
- 主机使用 Rust release，`RUSTFLAGS=-C target-cpu=native`，CPU 12 线程，预测宽度 3，启用原有重排、绑核、固定页内存和 CUDA Graph。模型为 Qwen3-4B-Instruct-2507-Q4_K_M，SHA-256 `3605803B982CB64AEAD44F6C1B2AE36E3ACDB41D8E46C8A94C6533BC4C67E597`。基线为本轮开始时的源码快照，配套测试入口在 Packed 使用原主机数组，最终版按控制台切换为设备 KV。
- 最终 [workload.exe](../output/engine-next-1216/verified-target/release/examples/workload.exe) SHA-256 `6B9AAF803AB3F18CE103FDF60D4728D6C5066D7118975AFA323EE1FCE00B3CB8`，[ask.exe](../output/engine-next-1216/verified-target/release/examples/ask.exe) SHA-256 `CECC0370B226A2F90C52742269527D69D5B9DD834E35B675A81A047923BC7F04`。数字来自服务测试入口，不含终端绘制。
- [无默认特性](../output/engine-next-1216/no-default.log) 35 项、[宿主所有目标](../output/engine-next-1216/host-all.log) 64 项通过。宿主忽略的 24 项中另跑 4 项，通过了 [Packed 输出头](../output/engine-next-1216/packed_head_matches_host_activation_bits.log)、[满载首批、取消补位、空闲后复用与工作区隔离](../output/engine-next-1216/packed_template_handles_full_first_pass_cancel_and_reuse.log)、[Tensor 调度一致性](../output/engine-next-1216/console_and_tensor_service_share_cold_forecasts.log)、[CPU 多线程一致性](../output/engine-next-1216/cpu_parallel_mixed_questions_match_single_thread.log)。余下 20 项未跑。
- 八套共 256 条新问句，归一化后无重复题面，覆盖 36 类场景，8 种不同场景组合。题面长 15–123 个 UTF-8 字节，含模板实际输入 11–39 token。最终三套短问和较长问的条数分别为 21/11、22/10、17/15。七八两套各含 32 个不同场景。每套包含一次额外的原题复问。实测复问的私有前缀命中均为零，长间隔后的重复输入不能充当热前缀样本。热命中由专门的回归测试核对。
- 14 份日志共 36 对正式轮次，1,188 条候选请求与各自对照的 token 序列、长度和停止原因一致。其中 66 条是误用相同二进制的追加运行，单列后其余为 1,122 条。题目由模板和不同场景变量组成，仍有语义相近的问题。不能推断真实问答准确率或跨后端精度等价。没有覆盖超出 128 字节的输入、错峰到达、键盘输入、AIOS 来宾、低显存回退实机和长期热稳定性。未用这些数据证明相对其他引擎达到两倍性能。
