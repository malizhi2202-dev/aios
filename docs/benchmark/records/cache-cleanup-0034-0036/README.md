# 2026-12-20 清理旧权重缓存

按用户确认，仅删除 output/cpu-0034/columns 和 output/cpu-0036/mixed。共 163 个文件，41.529 GiB。[逐文件清单](inventory.csv)和[盘符空间记录](result.json)。保留原始校验清单及版本标志，未备份大权重本身。历史实验日志、可执行程序、模型源文件和 0037 残差缓存均保留。

- 复跑 0034 或 0035 列布局前，按[列布局命令](../../../../aios-inference/README.md)从全 Q8 重新执行 pack-columns 与 verify-columns，目标目录用 output/cpu-0034/columns，核对 [manifest.tsv](manifest.tsv)。
- 复跑旧 fixed、guided 或重建 0037 前，按 [0036 准备命令](../../inference-sets/records/0036-cpu-guided/README.md)使用 BF16 原始权重、全 Q8 清单和 0033 校准日志重建 mixed 子目录。父目录已存在，跳过创建父目录步骤，将打包日志写到新文件，核对 [hashes.tsv](hashes.tsv) 和 [complete](complete)。现有 0037 可单独读取。
- 清理后全 Q8 和全 Q4 各 716 项、MTP 各 21 项、0037 共 161 项均按清单存在且非空。33 个原始 safetensors 分片均非空。未重新计算全部权重散列，未重启推理。
