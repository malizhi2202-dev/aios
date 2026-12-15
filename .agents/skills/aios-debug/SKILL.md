---
name: aios-debug
description: 排查 AIOS 工作台答非所问、误执行、系统信息不实、生成不停止、打断后串答或连续追问丢失。用于复现和修复具体故障。
---

# AIOS 工作台排障

先保留原话、前文、输入方式、实际状态、触发时机和期望结果。用最短可复现序列确定问题发生在哪一层。记录报错前后的面板、编辑器、提交字节、生成状态、工具调用和输出。

| 症状 | 优先检查 |
| --- | --- |
| 显示或提交文本与输入不同 | [键盘](../../../desktop-c/src/input/keyboard.rs)、[工作台](../../../desktop-c/user/workbench.rs) 的焦点、输入法、编辑与 UTF-8 字节边界。语音问题对照识别文本和提交文本。 |
| 问本机却讲概念，或引用命令触发了操作 | [意图识别](../../../desktop-c/src/desktop_intent.rs)、[本地回答](../../../desktop-c/user/local_reply.rs) 和 [工具处理](../../../desktop-c/src/agent_harness.rs)。分别测试查询、概念、命令、否定、翻译、引用。 |
| 编造 IP、设备或宿主机配置 | 对照 [设备清单](../../../desktop-c/src/arch/inventory.rs)、[来宾数据](../../../desktop-c/src/guest_info.rs) 和启动日志。区分未检测到、未配置和没有读取能力。 |
| 生成不停、串答或丢失上下文 | 跟踪 [模型交互](../../../desktop-c/user/model_ui.rs) 和工作台的 pending、cancelled、缓存、对话历史与绘制。核查正常结束、达到上限和主动取消分别如何收尾。 |

## 回归设计

- 对串答问题，在首问仍输出时输入第二问，另测 Esc、连续打断、正常追问和新会话。观察第二问提交后是否仍有首问输出、旧缓存或错误历史写入。排队串行答题无法证明中断有效。
- 对误操作同时断言回复内容和系统状态。例如“把清空回收站翻成英文”应给出译文，且回收站不变。针对原例增加近义表达及意图相反的对照题。
- 修复最早出现偏差的环节，先跑对应 Rust 测试，例如从仓库根目录运行 `cargo test --manifest-path desktop-c/Cargo.toml --test desktop_intent`。在 [隔离来宾](../aios-vmware/SKILL.md) 复测原序列和边界情况。形成里程碑候选版后做 [全量回归](../aios-regression/SKILL.md)，保留未解决问题。
