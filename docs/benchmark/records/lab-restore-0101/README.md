# 恢复 2026-12-22 下午版本 0101-C4FIX

以 [17:36 的冻结清单](../../inference-sets/records/0101-q8-strip/confirm/freeze.sha256)和 [18:49 切换前备份](../lab-q8-restore-0097-0098/solo97/before.json)核对工作区。用户指定回到下午最后版本。

已执行 [switch.ps1](switch.ps1)，校验并恢复 11 项源码和构建文件及两个构建目录。冻结清单 37/37 一致，EXE 摘要开头 B57B4D2B，DLL 开头 B4F94274。原 0097 重建目录留在 output/aios-lab-before-return-0101。用户随后用原表格明确指定 [0098 mix](../lab-restore-0098-active/README.md)，随即按该版本切换，0101 未重新跑分。0101 原件仍在 output/aios-lab-previous-0101 和 output/aios-lab-before-active-0098。
