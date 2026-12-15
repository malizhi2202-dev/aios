# AIOS 推理和对话使用说明

> 最新桌面操作和安装状态请看 [Desktop C 使用指南](AIOS-Desktop-C-quickstart.md)。下文保留上一版验证记录。

2026-12-13

新版 [VMware 来宾内 Qwen3 4B 试用说明](AIOS-guest-qwen.md) 包含启动盘散列、安装条件与测试记录。下文的 256 MiB 配置对应旧版和回退模式。

## VMware 桌面旧版

启动 VMware 库中现有的 **AIOS Desktop C - 2026.12.13**。已更新启动盘，服务盘保持原样。上一个启动盘备份为同目录 `boot-flat.vmdk.pre-dialog.bak`。启动盘 SHA-256 为 `1296D4F31554B134051B105B2782DB6B14F268EB7099EB6B1B037BB403A07A5C`，与后台 VMware 和 QEMU 测试所用的盘一致。

点击对话区，输入 `terminal` 并发送，再输入 `how`。换成 `pinyin` 再问 `how` 会得到不同的快捷键。中文按 Ctrl+空格，输入 `nihao`、`nishishui`、`zhongduan`、`dakaizhongduan` 或 `zenmeshuruzhongwen`，空格选词，回车发送。Ctrl+左右键回看本次对话最近 6 轮，Ctrl+N 开始新对话并清空这 6 轮。关机后不保留这些对话。

当前 256 MiB 来宾使用单独的 [小型字符模型](../desktop-c/user/dialog.rs)。[离线训练](../desktop-c/scripts/train-dialog.py) 使用手写的中英文工作台问答和 PyTorch，训练数据不含用户聊天。来宾内运行 Rust 整数推理，31,296 字节 INT8 权重直接打包到用户态工作台。输入特征由字符和相邻字符对构成，解码时按前一字符和位置生成下一个字符。追问 `how` 和“怎么做”时上一条问题的特征按 0.5 加权。没有通用多轮推理能力，超出训练范围可能答错。新对话和关机会清空上下文。

模型只能生成文字。明确输入 `echo:hello` 和 `approve:demo` 才会走对应的任务流程。审批、取消和 Shell 仍由原有机制处理。日常版本串口不再记录键盘扫描码或输入字符。单独构建的键盘诊断镜像保留输入测试所需的字符字段。

[中文截图](../desktop-c/dist/dialog-nihao.png) 和 [追问截图](../desktop-c/dist/dialog-follow.png) 来自 QEMU。 [VMware 后台验证](../desktop-c/dist/dialog-vmware.log) 覆盖首帧和输入等待，未在 VMware 手工输入。工作台占 138 / 144 页，启动包 629,290 字节。每任务页数上限由 128 扩至 144，总池仍为 256 页。

## 主机 4B 推理

在项目根目录使用 PowerShell 7。

```powershell
.\aios-chat.ps1 -Prompts '你好，你是谁？'
.\aios-chat.ps1 -Prompts '用一句话解释什么是显存。','23乘以7等于几？只回答数字。' -Batch 2 -Tokens 48
.\aios-chat.ps1 -Prompts '只用数字回答，29加13等于几？' -NoLog
```

快捷脚本使用本机已校验的 [Qwen3 4B Instruct 2507 Q4_K_M 权重](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/blob/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf)，存放于 `models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf`。共 2,497,281,120 字节，SHA-256 为 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`。下载走镜像站，校验值对照发布页。模型结构依据 [Qwen 配置](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/config.json) 和 GGUF 张量形状校验，支持 36 层、32 个查询头、8 个 KV 头和 Q4_K/Q6_K。使用自行实现的 Rust 推理与 CUDA 投影，不依赖 Ollama 服务。当前为纯文本、简化字节 BPE、贪心解码，每个输入最多 1024 字节，总上下文上限 2048 token。多条输入是独立请求。

完整参数入口仍为 [run-native-gemma.ps1](../R1-CONCURRENT-INFERENCE/scripts/run-native-gemma.ps1)。指定 `-Model qwen4` 选择 4B，省略时使用已有 Gemma 12B。沿用 [12B 的预算和批处理设置](AIOS-Gemma12-host.md)。`-Prefetch 0` 关闭预取，`1` 到 `4` 为队列深度，默认 2，`-WeightMiB` 控制每块最大体积。独立文件句柄读入归一化参数、输入嵌入和矩阵块，已驻留的嵌入从显存或内存读取。矩阵读取可以与当前计算重叠。GGUF 元数据、启动抽检、CUDA 上传与读回仍有同步步骤。权重驻留预算不含显存上下文、临时缓冲和 KV。尚未验证专用 HBM。

## 日志与保留

主机经 PowerShell 启动的推理按运行写入 `logs/inference`，每次一个 JSON 文件。保留时间、模型文件名、参数、退出码和耗时，提示词、输出和详细执行记录使用当前 Windows 用户的 DPAPI 加密。日志没有上传。命令行、手工重定向、系统终端历史以及直接调用可执行文件不受这个日志机制管理。测试目录的固定样例与性能报告单独保留。

```powershell
.\R1-CONCURRENT-INFERENCE\scripts\get-inference-log.ps1 -Last 5
.\R1-CONCURRENT-INFERENCE\scripts\get-inference-log.ps1 -Last 1 -ShowText | ConvertTo-Json -Depth 6
```

权重为 0.5 的“记录年龄小时数 / 24”次方，仅决定日志留存和查看时的权重，不更新模型参数。每次读取和写入时排除并删除满 7 天的记录，最多保留最新 64 条。没有常驻清理进程，闲置期间过期记录会留到下次访问。`-NoLog` 可关闭该次记录。来宾记录只存内存，不向主机日志复制。

## 本机复测

| 项目 | 结果 | 证据 |
| --- | --- | --- |
| 12B 低内存，2 路各 8 token | 同步 16.53、16.55 秒，预取 11.29、9.84 秒。平均耗时下降 36.1%，输出相同 | [读盘对照](../R1-CONCURRENT-INFERENCE/dist/io-results.log) |
| 4B 双路，3 个请求 | 批处理 3.29 秒，约 2375 MiB 权重驻留显存，原始输出与单独解码逐 token 对照通过 | [输出](../R1-CONCURRENT-INFERENCE/dist/qwen4-final.log) 与 [计时](../R1-CONCURRENT-INFERENCE/dist/qwen4-stats.log) |
| 4B 公共前缀 | 两道题分别回答 42、44。首次首 token 1.48 秒，后一次复用 12 个 token 并命中已加载权重，首 token 187 毫秒 | [前缀日志](../R1-CONCURRENT-INFERENCE/dist/qwen4-reuse.log) |
| 4B INT8 KV | 相同两题逐 token 对照通过 | [压缩测试](../R1-CONCURRENT-INFERENCE/dist/qwen4-int8.log) |
| 来宾功能 | 工作台问答、拼音、点击提交、审批、取消、导出通过 | [问答](../desktop-c/dist/dialog-qemu.log)、[拼音](../desktop-c/dist/dialog-pinyin.log)、[桌面](../desktop-c/dist/dialog-desktop-actions.log)、[审批](../desktop-c/dist/dialog-approval.log) |
| 主机日志 | 加密往返、衰减、过期、容量通过 | [日志测试](../R1-CONCURRENT-INFERENCE/dist/journal-test.log) |

12B 对照使用 `-Batch 2 -Tokens 8 -VramMiB 4800 -RamMiB 512 -WeightMiB 8`，按 0、2、2、0 顺序测试预取深度。计时覆盖生成和首次载入权重块，未计入编译、引擎初始化或单独对照。读取量包含文件系统缓存，不能视为物理 SSD 速度。4B 的第二次首 token 同时受模型热身和前缀复用影响。以上结果不替代 R1 原定延迟验收。