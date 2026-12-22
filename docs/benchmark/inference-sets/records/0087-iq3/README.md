# 0087 单层 IQ3 生成核验

d55cf4a + LAB-IQ3-01。32 道新题，预先固定答案，去掉首尾空白和 EOS 后严格匹配。首轮 Q8 对第 37 层路由专家 IQ3_XXS，单路，词表 DX12，Q8 MTP，FP32 KV，10 线程，96 槽，关闭 GPU 热点专家。运行 node docs/benchmark/inference-sets/records/0087-iq3/run.cjs base 和 mixed。仅检验功能、逐题质量和停止原因，不做性能排名。

## 首轮结果

| 配置 | 严格匹配 | 生成 token（含 EOS） | 停止原因 |
|---|---:|---:|---|
| [Q8 基线](base.txt) | 28/32 | 125 | 31 EOS、1 达上限 |
| [第 37 层全部路由专家换为 IQ3_XXS](mixed.txt) | 28/32 | 125 | 31 EOS、1 达上限 |

[逐题结果](report.json)和[对照汇总](check.txt)中，32 题输入、生成 ID 和停止原因全部相同。无新增失败，无修复。以下为从零开始的题号。

| 题号 | 预期 | 两组共同问题 |
|---:|---|---|
| 4 | 3 | 多输出 Markdown 加粗符号 |
| 8 | 睛 | 输出整句、加粗及标点 |
| 25 | 987 | 多输出英文说明，16 token 截断 |
| 26 | 冬秋夏春 | 输出冬夏秋春，次序错误 |

输入为宿主机脚本提交的文本，未启用思考模式。Windows Ryzen 9 8945HX、RTX 5070 Laptop 8 GB、32 GB RAM。两组同一可执行文件，配置及摘要在日志首行。唯一新增环境变量为 AIOS_LAB_IQ3_37=models。日志中 wfmt=Q8 表示主干，混合组另有 layer=37 标识。[矩阵与构建记录](../../../records/lab-iq3-01/README.md)说明分片和校验方法。

首次脚本因相对路径少一级[未找到模块](preflight.txt)，当时尚未发起推理。修复后按 base、mixed 顺序各跑一次。使用[题集](../../0087-iq3.tsv)和[预设答案](answers.json)，在根目录运行 `node docs/benchmark/inference-sets/records/0087-iq3/run.cjs check` 重新核对。首测日志禁止覆盖。仅保留可选入口。未测整模 IQ3、长文本、实际工具执行、并发或速度提升。
