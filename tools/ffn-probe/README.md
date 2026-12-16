# Qwen3-4B FFN 宿主探测复现

仅支持本仓库固定的 Qwen3-4B-Instruct-2507 Q4_K_M，Windows x86_64、AVX2，Node.js 与离线 Rust 依赖。以仓库根目录为起点。每次使用新的输出目录名。保留约 2 GiB 空间。构建器复制当前工作区里的 engine 源文件到 output，不修改源引擎和模型。使用 PowerShell 7，任一步骤失败后先查看日志。

```powershell
node tools/ffn-probe/build.cjs ffn-repeat
node tools/ffn-probe/run.cjs ffn-repeat docs/benchmark/inference-sets/0009-af03964be37cbc9d.tsv
rustc --edition 2024 -O -C target-feature=+popcnt tools/ffn-probe/analyze.rs -o output/ffn-repeat/analyze.exe
Push-Location output/ffn-repeat
./analyze.exe
node ../../tools/ffn-probe/layout.cjs
rustc -O --edition 2024 -C target-feature=+avx2 replay.rs
./replay.exe ../../models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf > replay.csv
node ../../tools/ffn-probe/summary.cjs
Pop-Location
node tools/ffn-probe/single.cjs ffn-repeat
```

省略 run.cjs 的题集路径会调用仓库生成器创建新的 32 题。上面是同题复现，非正式提速测试。脚本的通道排名和数据集划分固定，要求每题有至少四个输出 token 才可按原规则取中点和上一个位置。如果模型提前结束导致条件不满足，保留原始数据，单独说明样本不足，不重抽题。

- base.log 和 trace.log 为未插桩和插桩的 CPU 原始输出。每行依次记录轮次、批次、请求、输入长度、命中、停止原因、批次和请求时间、前向次数、计算位置、模板节省、token ID、时间戳和文本。第 11 批为重复核对，未计入统计。二进制文件仅用于本机回放。
- trace.bin 按确认输出事件记录。小端 u32 请求 ID、u32 目标 token，随后 36 层分别记录 3 个 f32（残差范数、FFN 输出范数、激活步长）和 9728 个 i16 量化激活。norms.bin 为 36 × 9728 个 f32 的 Down 列范数。
- positions.csv 的 pos 从 0 开始，0 对应提示末位置产出的首 token。激活统计取 pos ≥ 1，links.csv 取 pos ≥ 2。links 中的数量单位为命中的通道数，除以 973 得召回率。模型各层编号 0–35。预测只在第 1–35 层、题号 16–31 上计算，其他行用 -1 表示无预测。
- channels.csv 按层和平均局部贡献平方占比降序排列，通道从 0 编号。replay.csv 保存每题中点 FFN 输出的相对 L2 误差，0.1 表示 10%。layers.csv 的百分比列已乘 100，blocks256 是块数，first_changed 是题数。changed-ids.tsv 每行首项为层号，后续为首 token 变化的题号。
- first.log 是原题改为上限 1 后的无消融对照。dropN.log 在整个提示的第 N 层将 FFN 残差分支清零，保留注意力。单通道实验的 mask9728.log 是无屏蔽哨兵，另外两份 mask 日志按第 35 层的第 1 和第 4864 名通道分别屏蔽，全程保留量化步长并更新分组和。
- 所有日志均由宿主 CPU 服务生成，不表示 GPU、来宾、键盘或语音验收。探针采集有额外开销，不用于吞吐比较。
