# 0082 历史 29 号第二次诊断

第一次原题复跑时，预填充阶段出现长时间停顿。保留[首次原始记录](../0082-q8-ple/replay.json)，完成四轮新题后，将同一份 run.cjs、check.cjs 和 replay.cjs 复制到这个新目录执行。未清理系统缓存，未改引擎、模型、参数或输入。

第二次复跑 172.200 秒，[32 题](replay.json)的输入、输出、停止、草稿和缓存计数与 0081 E1 一致。第 29 题首字 1.303 秒，生成 15.45 token/s，PLE 0.74 ms/token。最长采样间隔 517 ms。两次均未重现历史生成尖峰。仅作诊断，未纳入新题对照。

见[完整报告与命令](../0082-q8-ple/README.md)、[原始日志](q8-k42rxs96-mixed-replay.txt)、[GPU 采样](q8-k42rxs96-mixed-replay.csv)。从仓库根目录只读复核如下。

```powershell
node docs/benchmark/inference-sets/records/0082-q8-ple-repeat/replay.cjs --check
```
