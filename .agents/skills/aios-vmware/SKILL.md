---
name: aios-vmware
description: 在 AIOS 需要隔离构建测试盘、启动 VMware 来宾、观察启动或采集问答串口证据时使用。适用于测试环境，正式盘交付另见 aios-release。
---

# AIOS 虚拟机实测

## 选定环境

以下问答批测命令在 `desktop-c/` 用 PowerShell 7 执行。先看 [本地复跑说明](../../../desktop-c/tests/dialog_suite/README.md) 和 [准备脚本](../../../desktop-c/tests/dialog_suite/prepare.ps1)。其他专项测试从 [来宾脚本目录](../../../desktop-c/scripts/) 查对应入口，先核对它使用的虚拟机、磁盘和成功条件。

- 查找 VMware Workstation 的 vmrun，记录 `vmrun -T ws list`。限定本次实例的绝对 VMX 路径。核对磁盘描述符、实际后端文件和串口目标，排除 Ubuntu、日用盘、持久化共享写盘和有锁的夹具。
- 核实本地 Rust 工具链、当前版本的 guest-qwen EFI、模型盘和停机的测试夹具。全量题库对离线硬件有固定要求，查看 [检查条件](../../../desktop-c/tests/dialog_suite/full-replay.cjs) 中的 CPU、网卡、音频、USB、磁盘与安全启动标记。配置不匹配应另建对应环境，不能修改日志或忽略断言。
- 在干净副本运行 `./tests/dialog_suite/prepare.ps1`。已有 `dist/qa1500` 时先核实来源，旧实验室应保留，改用干净副本准备。准备步骤会复制源码和内核，[批量构建](../../../desktop-c/tests/dialog_suite/build.ps1) 又会读取工作区的 workbench.rs。候选版变化后重新准备，防止混用新旧文件。

## 执行批次

由 [全量回归](../aios-regression/SKILL.md) 生成输入，再运行 `./tests/dialog_suite/build.ps1 -Batch $batch`。记录构建日志和启动盘摘要。核对生成的 qa.vmx 禁用网络，工作盘为批次私有，模型盘指向实验室副本。构建和运行均按批串行。

```powershell
$vmx = (Resolve-Path -LiteralPath "dist/qa1500/$batch/qa.vmx").Path
& $vmrun -T ws start $vmx nogui
if ($LASTEXITCODE) { throw 'VMware 启动失败' }
```

检查本批新生成的 guest.log。问答驱动须有 `AIOS QWEN SHA256 PASS`、完整记录和 `stage=88 count=1 value=0`。出现 PANIC、SELFTEST FAIL、stage=99 或长时间无进展时记录末条、进程状态和日志，定位失败后使用新批次复跑。结束标记只代表驱动完成。

核对路径和本次启动记录后仅关闭自己的测试实例，再次列出运行列表，确认释放后再启动下一批。批量驱动绕过硬件输入，键盘、输入法、语音或打断时序需通过对应交互链路另测。
