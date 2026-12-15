# 本地 Gemma 4 12B 推理实验与 R1 验证

> **最新版本**　见 [来宾小模型、主机 Qwen3 4B、异步预取和日志](AIOS-native-inference.md)。下文记录更新之前的验证结果。

2026-12-13

## 怎么运行

在仓库根目录打开 PowerShell。主机脚本从本机模型清单定位已有 GGUF 文件。它只读取模型文件，不启动 Ollama，不访问网络，不向来宾发送消息。可以用 `-Model` 显式指定相同布局的权重文件。仅适用于已知来源的 Gemma 4 12B Q4_K_M 文本模型。

```powershell
.\R1-CONCURRENT-INFERENCE\scripts\run-native-gemma.ps1 -Prompts '你好','hello','1+2等于几？只回答数字。' -Batch 2 -Tokens 16 -Prefill 4 -HeadTile 2 -WeightMiB 8 -Compare
.\R1-CONCURRENT-INFERENCE\scripts\run-native-gemma.ps1 -Prompts '你好','hello' -Batch 2 -Tokens 8 -Prefill 4 -HeadTile 2 -WeightMiB 8 -RamMiB 1536 -KvInt8
.\R1-CONCURRENT-INFERENCE\scripts\run-native-gemma.ps1 -Prompts '1+2等于几？只回答数字。' -VramMiB 0 -RamMiB 512 -Tokens 1
```

脚本按需用 Rust 2024 构建，`-Rebuild` 强制重编。Windows 下使用系统 NVIDIA 驱动动态加载自写的 CUDA 矩阵投影内核，仓库提供 compute_80 PTX。改动 `quant.cu` 时在 examples/gemma12 目录运行 `python compile.py <NVRTC动态库的完整路径>` 再重编。无兼容驱动或设备初始化失败时走 Rust 多线程 CPU。模型调度、权重解析、分词、注意力、KV 缓存、归一化和采样均由 Rust 代码实现。

| 参数 | 含义 |
| --- | --- |
| Batch 1–8 | 最大同时活跃请求数。多路模式按轮混排预填充和解码，空槽接入队列下一条请求，各槽独立保存 KV。单路模式可复用上一条请求的公共前缀。 |
| Prefill 1–8 | 单轮每请求预填充上限，同时受每轮合计 8 个位置限制。 |
| HeadTile 1–16 | 每组头共用已解压 K/V 的计算分块大小，不会改变模型的头数。 |
| Tokens 1–512 | 每条请求生成上限。提示和生成总长限制为 2048 token，原始输入最多 1024 字节。 |
| VramMiB / RamMiB | 量化矩阵常驻预算，默认 5100 / 2048 MiB。设备先留出余量，后续块按显存、内存、模型文件顺序放置。临时缓冲、KV、文件系统缓存和运行时另计。 |
| WeightMiB 1–128 | 权重按完整矩阵行切块。冷块从文件按偏移读取，GPU 运行时复用暂存缓冲。 |
| KvMiB / KvInt8 | KV 有效数据默认预算 512 MiB，按最长请求保守限制槽数。可选每 32 个元素共享一个 FP32 缩放因子的 INT8 压缩。默认 FP32。 |
| Compare | 诊断用。在实际并发数大于 1 时再逐条解码，检查输出 token 和停止位置。 |

## 验证结果

以下是本机单次运行结果，原始文件在 R1-CONCURRENT-INFERENCE/dist。模型有 48 层，权重文件长 7,381,382,048 字节。采样为贪心，输出限制为文本，输入使用该模型的固定对话模板和简化 BPE，尚未做完整分词兼容性评估。

- [双路混排与逐条对照](../R1-CONCURRENT-INFERENCE/dist/gemma-final.log) 共 3 个请求，输出“你好！请问有什么我可以帮你的吗？”、“Hello! How can I help you today?” 和“3”。批处理共 13.71 秒，含首次载入矩阵，不含后续单独对照。权重约 5099 MiB 常驻显存、1921 MiB 常驻内存。逐条对照中后两次各复用了 4 个模板 token。两组各 3 × 32 输出的 CPU 与 CUDA 比对最大绝对误差为 0.00000133。
- [FP32](../R1-CONCURRENT-INFERENCE/dist/gemma-fp.log) 和 [INT8](../R1-CONCURRENT-INFERENCE/dist/gemma-int8.log) 使用相同的两条问候，均生成 8 个 token。KV 峰值有效数据由 28,224 降至 7,938 KiB，减少 71.875%。分别耗时 10.63 和 10.76 秒。小样本不能证明普遍等价或加速。两次均累计读取 9,737 MiB 权重，超过文件大小，验证了预算不足时回读。计数包含操作系统页缓存命中，不代表物理 SSD 吞吐量。
- [开放式中文问题](../R1-CONCURRENT-INFERENCE/dist/gemma-open.log) 测试两条输入“用一句中文介绍你自己。”与“列出三个中国城市，用逗号分隔。”，双路共 20.59 秒，后一条回答“北京,上海,广州”。逐条对照一致。
- [CPU 实测](../R1-CONCURRENT-INFERENCE/dist/gemma-cpu.log) 关闭 GPU、权重内存预算 512 MiB，23 个输入 token，首个输出“3”用时 35.98 秒。只测了单个输出 token。
- [引擎单测](../R1-CONCURRENT-INFERENCE/dist/gemma-unit.log) 覆盖 Q4_K、Q6_K、INT8 分组误差与容量、分组注意力、文本选词。可在 R1-CONCURRENT-INFERENCE 目录运行 `cargo test --offline --locked --example gemma12`。
- [R1 逻辑回归](../R1-CONCURRENT-INFERENCE/dist/r1-prefix-test.log) 共 52 项。服务按工作区和模型指纹复用完整缓存前缀，继续处理新增的提示词。每轮默认预填充 2 个 token，可用 `set_prefill_chunk` 设置 1 至 8。接近 4096 字节配额时允许释放可选快照，保留活跃解码需要的 KV。
- [R1 QEMU](../R1-CONCURRENT-INFERENCE/dist/prefix8-qemu.log) 验证 8 个客户端和 1 个服务进程、授权、流式结果、IPC 清理、磁盘不变及独立串口检查。该测试使用来宾固定小模型。R1 的 ≤2 倍延迟门槛仍待通过。

## 使用边界

VMware 桌面当前支持本机问候、原生任务和审批。12B 实验运行于 Windows 主机，未接入桌面或来宾的工作区授权服务。本地模型清单只找到 12B 对话模型和两份 ASR 模型。没有用 4B 权重测试。显存预算按设备空闲容量计算，没有针对 HBM 的硬件检测或实机测试。冷块目前同步读取，未实现异步预取、跨进程分页 KV 或物理 SSD 基准。单进程命令行仅适用于同一用户的输入。

调度、存储与模型格式参考 [vLLM 分块预填充](https://docs.vllm.ai/en/latest/configuration/optimization/)、[SGLang 分层缓存](https://docs.sglang.io/docs/advanced_features/hicache_design)、[GGUF 文件格式](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) 和 [Gemma 4 结构](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py)。
