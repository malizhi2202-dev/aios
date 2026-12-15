---
name: aios-release
description: 当用户要求生成、核验、交付、安装或回滚 AIOS VMware 启动镜像时使用。区分候选包、已验证发行包和实际安装状态。
---

# AIOS 镜像交付

先明确交付物是启动盘对、完整虚拟机还是更新指定实例。记录目标构建、测试证据和用户授权范围。未达 [验收条件](../aios-milestone/SKILL.md) 的产物标记为候选并列出风险。

## 构建及核验

- 从干净的正式源码构建，排除实验室的 batch.rs、qa_run、测试问题文件及自动输入和 smoke 配置。核对 EFI 的版本、目标和 guest-qwen 特性，确认与本版工作台匹配。不要把批量测试盘直接交作日用盘。
- 下列示例用于 Qwen 交互工作台，在独立构建副本的 `desktop-c/` 执行。先确定已构建的正式 EFI 绝对路径 `$efi`，创建并验证空的专用输出目录 `$out`。在独立 PowerShell 会话中运行，避免继承测试环境开关。

```powershell
$env:AIOS_GUEST_QWEN = '1'
$env:AIOS_QWEN_SMOKE = '0'
./scripts/build-task-bundle.ps1 -M33Workbench -M33Interactive
./scripts/build-task-vmware-bootdisk.ps1 -BootVmdk (Join-Path $out 'boot.vmdk') -EfiFile $efi -RootFile ./dist/AIOSROOT.BIN
```

- [构建工作台](../../../desktop-c/scripts/build-task-bundle.ps1) 会更新 dist。[生成启动盘](../../../desktop-c/scripts/build-task-vmware-bootdisk.ps1) 会写入描述符和同目录的 boot-flat.vmdk。两文件一起交付，检查描述符引用、磁盘长度、压缩包内文件和 SHA-256。声明是否包含 VMX、模型盘和服务盘以及对现有数据盘的依赖。
- 正式启动盘在 [隔离测试来宾](../aios-vmware/SKILL.md) 上单独核对模型加载、桌面等待输入、普通问答和中断。保存串口和哈希。批量驱动的 stage=88 不适用于正式盘。若只做了打包校验，明确标注正式包未启动验证。

## 安装或回滚

仅按明确授权操作指定实例。核实绝对 VMX 路径、停机状态、磁盘锁、快照链和原始摘要。保留可恢复的旧启动盘与配置，保护服务盘、个人数据和 Ubuntu。已有 [安装脚本](../../../desktop-c/scripts/install-qwen-vm.ps1) 针对指定 Desktop C 实例且要求专用验证证据，检查脚本目标与参数后再决定是否适用，不能套用到其他实例。

执行后核对目标哈希、服务盘不变和实际启动情况。失败时保留现场，按已授权的恢复范围还原并复核。区分已打包、已安装和已启动验证。远程推送与旧镜像清理按单独授权处理。
