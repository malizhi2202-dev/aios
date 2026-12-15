---
name: aios-regression
description: 在 AIOS 里程碑验收、同数据集复测、对比版本或排查功能退步时，运行并核对固定集和全部扩展题，输出逐题差异。
---

# AIOS 全量回归

## 准备同一候选版

读 [测试规范](../../../AIOS-TESTING.md) 和 [复跑方法](../../../desktop-c/tests/dialog_suite/README.md)。在 `desktop-c/` 使用 PowerShell 7 和 Node。先找上次归档的完整清单及关联报告，核对题集摘要和评分口径。缺基线时可以保存首次成绩，不能宣称无退步。

按 [虚拟机实测](../aios-vmware/SKILL.md) 准备隔离环境。每轮在同一 PowerShell 会话中设置新的 AIOS_QA_LAB 目录名（例如 qa-actions-05），保持准备、构建和评分一致。冻结版本后按 [扩题流程](../aios-dataset/SKILL.md) 新增一批随机题，与所有旧题及历次随机题一起实测并纳入清单。每轮选未使用的批次名和新报告目录，保存源码版本及未提交差异、内核、模型、各盘摘要。代码变化后重新跑整轮，不能复用上一版成功批次。

## 生成及执行

```powershell
$run = Get-Date -Format 'yyyyMMddHHmmss'
node tests/dialog_suite/replay.cjs "sys-$run" 1-1000
node tests/dialog_suite/replay.cjs "flow-$run" 1001-1200
node tests/dialog_suite/replay.cjs "chat-$run" 1201-1500
Get-ChildItem tests/dialog_suite -Filter 'holdout-???.json' | Sort-Object Name
```

每条命令检查退出码。固定集三批共 1,500 项、2,560 条输入。对每个扩展文件读 cases 的首尾 ID，检查连续性后用 [replay.cjs](../../../desktop-c/tests/dialog_suite/replay.cjs) 另建一个以 flow 开头的批次。保持原顺序和 cont，逐批构建、启动、等待、关闭、归档。每批都要验证输入和日志条数。不要把同一场景的多步计成多项。

## 复核与比较

1. 用 [read.cjs](../../../desktop-c/tests/dialog_suite/read.cjs) 还原输出。每道问答按实际状态和原预期复核，记录题号、[digest](../../../desktop-c/tests/dialog_suite/score.cjs) 生成的 hash、why 和可选 issue。仅复用同环境同规则且摘要完全相同的判定。操作题检查每步状态及调用顺序。单纯命中关键词、生成零 token 或驱动正常结束均不足以判对。
2. 先创建全新输出目录并填好复核文件。以下变量分别指本轮固定集复核与报告、单个扩展的名称、批次、复核与报告。首次扩展省略最后一个旧报告参数，已有扩展必须带上。按 [扩展评测](../../../desktop-c/tests/dialog_suite/extension.cjs) 的实际检查范围补核字数、事实和格式，不能假设它覆盖固定集的所有规则。

```powershell
node tests/dialog_suite/full-replay.cjs "sys-$run" "flow-$run" "chat-$run" $fixedReview $fixedReport
node tests/dialog_suite/extension.cjs $set $batch $review $report $oldReport
```

3. 按复跑说明生成本轮清单，fixed 和每个 holdout-NNN 对应相对于清单的结果路径。运行 `node tests/dialog_suite/all-sets.cjs $previousManifest $currentManifest`。检查退出码和 JSON。缺测、重用、题集变化或新增失败时保留证据并定位；发现某批退步也要完成其他可测批次。
4. 分列各集通过数、首次新题、共同题号中 regressed、recovered 和全部 remaining。列出退步的原回答、新回答和失败原因。无新增失败不代表全部正确。当前 comparison.cjs、verify.cjs 和 milestone.test.cjs 有历史轮次或题量假设，复用前检查适配性。新轮以完整清单与 [全量检查](../../../desktop-c/tests/dialog_suite/all-sets.cjs) 为准。
