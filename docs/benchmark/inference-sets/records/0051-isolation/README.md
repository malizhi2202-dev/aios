# 0051 开关隔离。见 [命令](../0050-accept/isolation.ps1)。在独立 guide 构建仅添加输出 ID 日志，对默认及 0045 环境逐个检查 0.6B 与 4B，含 0.6B 草稿，32 题各 8 token，仅验证功能。

默认环境与 AIOS_QWEN4_PREFILL=0045 下分别运行 0.6B 和 4B 通用模型，各自 32 题、256/256 token 跨开关一致。程序自检推测、8 路与贪心一致，4B 额外校验 0.6B 草稿。仅确认 GenericModel 功能隔离，未测专用 0025-A 或小模型吞吐等价。程序散列与日志在 [0050](../0050-accept/) 下的 isolation-hash.txt、iso-06-default.txt、iso-06-0045.txt、iso-4-default.txt、iso-4-0045.txt。
