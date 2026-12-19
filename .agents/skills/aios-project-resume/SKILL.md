---
name: aios-project-resume
description: 当用户要求接手 AIOS、熟悉其他模型的改动、查进度或继续中断的开发时，重建工作区状态并核实已有证据。
---

# AIOS 接手与恢复

在仓库根目录先读 [断点](../../../AIOS-CHECKPOINT.md) 开头的恢复规则，再按任务 ID、模块名和最近记录定位相关行。结合 [路线图](../../../AIOS-MILESTONES.md) 和 [验证规范](../../../AIOS-TESTING.md) 判断依赖。旧记录与新证据不一致时，保留冲突信息并说明采用哪份证据。

## 恢复现场

1. 执行 `git status --short --branch`、`git log -5 --oneline`、`git diff --stat`、`git diff --cached --stat`。按任务查看具体差异和新文件。未提交修改的作者不明时，不推定归属，不重置工作区。
2. 对照 [源码导航](../../../README.md) 确认实际构建入口。历史 M 系列目录、旧压缩包和当前 desktop-c 可能来自不同版本。核对日志内版本、启动盘和模型摘要，必要时用 `Get-FileHash -Algorithm SHA256 -LiteralPath` 计算实物摘要。仅靠文件时间或目录名不能确认版本。
3. 检查已有测试任务是否仍在执行。对中断的运行核实结束标记、题量和产物，保留不完整证据，缺证的结论列为待复核。区分旧版已通过、本版待测和当前失败。
4. 接手实验时先运行 `node tools/experiments.cjs 进行中` 和 `node tools/experiments.cjs --check`，对照[台账](../../../docs/benchmark/EXPERIMENTS.md)、断点和原始日志。用户要求继续时，按[记录模板](../../../docs/benchmark/EXPERIMENT-TEMPLATE.md)补记上次未落档的结果、失败或中断原因，保留原始证据。已完成的同条件实验直接复用，仍在运行的任务不重复启动。推理实验沿用 [aios-inference](../aios-inference/SKILL.md) 的逐项记录流程。

用户只要求熟悉时，概述改动范围、可复用的结果、风险与下一步，不改文件。要求继续时，从目标所依赖的首个未完成项开始，按需调用 [排障](../aios-debug/SKILL.md) 或 [验收](../aios-milestone/SKILL.md)。
