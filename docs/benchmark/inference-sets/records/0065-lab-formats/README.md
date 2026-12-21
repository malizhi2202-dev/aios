# 0065 独立引擎的混合精度与全 Q4

沿用 0064 最终构建，先完整执行 Q8＋局部 Q4 和残差补偿，再测全 Q4。分别比较 CPU 基线和 D3D12，先用 0062 四题回归，再用新题测试。

## 配置与检查

沿用 [0064 最终独立构建](../0064-dx-q8/README.md) 及同一机器。程序、DLL、生成器、模型索引及残差策略见[摘要](freeze.csv)。运行顺序为全 Q8 的 0063 与 0064 完成后，先执行这里的混合精度，再执行全 Q4。脚本按 tag 串行，每次一个进程。FP32 KV，MTP 自动深度，按块预填充，公共头 16，预载关闭。

- 混合精度显式指定 output/cpu-0037/residual，使用 Q8 主模型、Q8 草稿、Q8 词表与 30 层局部 Q4 策略和补偿。CPU 8 线程，每层 88 槽，1 路和 8 路都打开 residual。对照只更改 GPU 词表开关。
- 全 Q4 使用 Stripe16、映射专家、256 槽和 Q4 草稿。单路 8 线程，GPU 只负责词表。8 路 16 线程，GPU 负责词表及末 10 层路由专家，CPU 负责其他部分。
- 生成器 `node tools/New-InferenceSet.cjs formats65` 遇到[网络中等题耗尽](generate1.txt)，在旧候选全部用完时补充五个不同场景，保留原去重与字节限制，用相同种子[生成成功](generate2.txt)。[原题](../../0065-formats65.tsv)和[32 题 × 16 实际输入](short.tsv)均留存，未用重抽选取题目。仅用于单机推理性能和等价性检查，不是来宾操作验收。
- 新题测速前，分别取 [0062 前四题](../0062-cpu-transfer/quick.tsv) 做跨版本回归。混合精度 GPU 核对 20,113,920 个分数，全 Q4 核对 52,277,760 个标量（含 11,440 次路由专家向量计算）。校验时复算，耗时不计入速度排名。计算正确性比较限定在同种精度，不把不同精度输出强行判为一致。

## 混合精度结果

[逐轮指标](mix-results.json)。同一精度和并发度内的请求、token 和停止原因完全相同。解码为总生成速度，首字不计，全程含输入不含进程初始化。进程耗时包含初始化。每种配置一轮，仅为探索。

| 分工 | 解码 token/s | 全程 token/s | 首字中位 s | 波次 P95 ms | 进程耗时 s |
|---|---:|---:|---:|---:|---:|
| [1 路 CPU](mix-b-short.txt) | 12.87 | 6.35 | 1.32 | 245 | 82.48 |
| [1 路 GPU 词表](mix-h-short.txt) | 12.88 | 6.41 | 1.30 | 268 | 85.64 |
| [8 路 CPU](mix-b-eight.txt) | 16.38 | 7.84 | 9.01 | 924 | 67.16 |
| [8 路 GPU 词表](mix-h-eight.txt) | 16.72 | 7.94 | 8.89 | 909 | 70.10 |

8 路生成约 +2.07%，两组 GPU 进程总耗时均增加，暂不启用。未验收反向混合复测、混合精度的额外 2 路和 4 路、独立质量集及长上下文。

## 复现与核验

原始命令如下，根目录 PowerShell。对已有结果只运行 report.cjs，按精度汇总。原日志使用独占创建，不覆盖旧结果。复跑使用新的标签后缀，并在 [check.cjs](../0063-lab-q8/check.cjs) 指定相对路径进行逐题核对。

```powershell
$d='docs/benchmark/inference-sets/records/0065-lab-formats'
.\tools\Build-Qwen4Dx.cmd
if ($LASTEXITCODE) { throw 'Build failed' }
node "$d/run.cjs" mix-b-quick mix-hv-quick mix-b-short mix-h-short mix-b-eight mix-h-eight
node "$d/report.cjs" mix
node "$d/run.cjs" q4-b-quick q4-ev-quick q4-b-short q4-h-short q4-b-eight q4-e-eight
node "$d/run.cjs" q4-e-eight-b q4-b-eight-b q4-h-short-b q4-b-short-b
node "$d/report.cjs" q4
```

标签 b 代表 CPU，h 代表 GPU 词表，e 代表 GPU 词表与末 10 层专家，带 v 表示 CPU 同步复算，后缀 -b 表示反向次序复测。单个标签对应独立进程，设备文件缓存不强制清除。核对各标签的首行环境、waves 头和退出码，按同精度同题集同宽度比较。不得跨题集直接比较全 Q8 和这里的混合精度及全 Q4。

## 全 Q4 结果

[汇总与核对](q4-results.json)。相同宽度内四轮的输入、输出 token 与停止原因完全一致。两轮合并按总生成数除以总解码时间，进程秒数取均值。

| 路数与分工 | 两轮生成 token/s | 合并生成 token/s | 含输入 token/s | 进程均时 s |
|---|---:|---:|---:|---:|
| 1 路 CPU | [20.15](q4-b-short.txt) / [26.47](q4-b-short-b.txt) | 22.88 | 12.65 | 43.11 |
| 1 路 GPU 词表 | [25.38](q4-h-short.txt) / [25.45](q4-h-short-b.txt) | 25.41 | 14.12 | 42.56 |
| 8 路 CPU | [41.93](q4-b-eight.txt) / [41.26](q4-b-eight-b.txt) | 41.59 | 19.78 | 28.71 |
| 8 路 GPU 词表和末 10 层专家 | [43.04](q4-e-eight.txt) / [38.94](q4-e-eight-b.txt) | 40.89 | 19.83 | 32.85 |

单路按 CPU、GPU、GPU、CPU 顺序，GPU 合并高 11.1%，但 CPU 在最后一轮反超。换权重后的最早四题只有 11.88，系统缓存未控制，不能确定整个差异都来自算法。8 路按 CPU、GPU、GPU、CPU 顺序，合并解码下降 1.7%，未超过历史 0061 的预热成绩。保留可选 GPU 路径，默认维持纯 CPU。全 Q4 的 2、4 路和跨精度质量未在本轮实测。三档均未达到全部目标。
