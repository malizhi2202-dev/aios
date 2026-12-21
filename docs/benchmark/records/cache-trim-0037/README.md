# 0037 混合精度缓存精简核对

2026-12-20，清理完成。固定当前 40 层 policy。使用 [0065 完整权重对照](../../inference-sets/records/0065-lab-formats/README.md) 的 32 题、同一程序与模型复测，验证精简目录的输出等价性。未重新测速或更改冻结引擎。

## 精简与验证

1. 核对 [加载逻辑](../../../../aios-inference/src/host/qwen4/channel/guided/residual.rs#L411)、[策略](policy.txt)和[文件清单](inventory.csv)。模式 2 的 10 层直接使用全 Q8，移除 gate、down、diff、guide。模式 0 的 10 层只用 gate 和 down，移除 diff 和 guide。模式 1 的 20 层全部保留。
2. [冻结摘要](freeze.csv)包括 0065 的程序、DLL、输入、基准日志及量化清单。使用 0065 已归档的 short.tsv，未调用后续变更过的出题器。在 output/cpu-0037/residual-trim-check 中仅为保留的 103 个文件建立硬链接。首次创建被沙箱拒绝，核对目录为空后获准重试成功。只读取，原缓存保持完整直至对照通过。
3. 仓库根运行 `node docs/benchmark/records/cache-trim-0037/validate.cjs`，脚本逐组读取原有日志首行配置，将权重目录改为独立目录。Windows 8945HX、32 GiB、RTX 5070 Laptop 8 GiB，8 线程、88 槽、FP32 KV、Q8 MTP、D3D12 词表、residual=true，单次生成上限 16。[单路](trim-1.txt)与 [8 路](trim-8.txt)各 32 题、512 个 token。逐请求核对输入、输出、长度与停止原因，[全部相同](validation.log)。仅覆盖该配置，未测长回答和其他策略。复跑时在同级独立目录放置脚本，重新创建临时权重目录，避免覆盖历史日志。
4. 删除前逐项核对 60 个未使用文件与[原始清单](original-hashes.tsv)中的 SHA-256。移除 [60 个文件](removed-hashes.tsv)，共 8202588160 字节。清除测试硬链接后，按[精简清单](active-hashes.tsv)校验剩余 101 项，另核对原 hashes.tsv、complete 及冻结摘要。[核验结果](after.json)记录缓存为 22295461492 字节。

## 后续使用

原目录 output/cpu-0037/residual 的 hashes.tsv 保持原值以保留原打包标识和调度缓存键。它包含已移除的条目。当前目录只有本次 policy 所需的数据，完整包校验应使用完整副本。更换策略或需要全量复现时，先按 [0036 重建说明](../cache-cleanup-0034-0036/README.md) 恢复旧混合缓存，再按照 [0037 转换过程](../../inference-sets/records/0037-cpu-waves/README.md) 输出到新目录，保留原实验日志并核对完整清单。
