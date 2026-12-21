# 20261221 通用引擎入口验证

已接入独立程序 `aios-lab.exe`。在 Windows、Ryzen 9 8945HX、32 GB、RTX 5070 Laptop 8 GB 上按 4B、0.6B、35B 顺序串行验证。基线 d28fe2f 原来只进入 Qwen4 35B。本次从固定 Git 提交 dc99050 提取自研通用加载、计算、分页 KV 和文件格式模块，编入新程序。没有启动旧引擎。使用归档固定题核对功能，未进行性能、质量或多路排名。

| 模型 | 实测方式 | 结果 |
|---|---|---|
| [Qwen3 4B](final/4.txt) | [配置](final/4.json)和[模型信息](final/4.err.txt)，36 层，隐藏维度 2560，253 个重排矩阵 | 32/32 题共 512 token 与历史一致 |
| [Qwen3 0.6B](final/06.txt) | [配置](final/06.json)和[模型信息](final/06.err.txt)，28 层，隐藏维度 1024，197 个重排矩阵 | 32/32 题共 512 token 与历史一致 |
| [Qwen4 35B-A3B](final/35.txt) | [配置](final/35.json)和[DX12 计数](final/35.err.txt)，10 线程，单路全 Q8、FP32 KV、Q8 MTP、K42、96 槽 | 四题输入、输出和停止原因均一致，37 次 DX12 词表调用，热点专家处理 29195 个向量 |

小模型使用 [0054 的固定 ID](../../inference-sets/records/0054-gguf-resident/ids.tsv)，对照首次单路 [4B 草稿验证结果](../../inference-sets/records/0054-gguf-resident/4-0.txt)与 [0.6B 单模型推测结果](../../inference-sets/records/0054-gguf-resident/06-0.txt)。本次两者均单独加载 Q4_K_M，CPU 8 线程、matrix 布局、FP16 KV、贪心生成，不预热、不传停止符，每题固定 16 token，进程内重复使用权重，逐题清空 KV。35B 用 [0068 的四题](../../inference-sets/records/0068-q8-cold/quick.tsv)和[参考结果](../../inference-sets/records/0068-q8-cold/q8-v42fs96-quick-a.txt)，沿用 0081 组合 E 参数验证兼容性。以上均单路，未调优。

[文本验证](text.cjs)单独读取每个小模型的词表，两份 32 题的输入 ID 全部与历史相同，另测中英文、数字、表情往返。三种模型分别用中文问题验证 [4B](4B-text.txt)、[0.6B](0.6B-text.txt) 和 [35B](35B-text.txt) 的 16 token 截断输出，见[核对结果](text-run.txt)。通用入口还验证了合成 Llama 稠密模型、停止符、上下文上限、非法 ID 和请求隔离。合成 MoE 覆盖四种文件容器和 11 种权重精度。这些测试不能替代其他实际模型的逐项验证。小模型 GPU 路径未接入。

## 构建与复查

仓库根目录运行以下命令。构建使用本机指令集，测试合计 111 项通过，6 项原有离线测试忽略。只核对存档时执行最后五条命令。

```powershell
tools/Build-Qwen4Dx.cmd general
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --release --locked --offline --manifest-path aios-inference-lab/Cargo.toml --target-dir output/aios-lab
$d='docs/benchmark/records/20261221-general-lab'
node "$d/verify.cjs" --check
node "$d/final/verify.cjs" --check
node "$d/text.cjs" --check
node tools/experiments.cjs --check
```

再次实测时将 [verify.cjs](verify.cjs) 复制到新建目录和其中的 final 子目录，复制 [text.cjs](text.cjs) 与 [modules.ps1](modules.ps1) 到新建目录。去掉 --check 后按同样顺序执行，随后运行 modules.ps1。脚本拒绝覆盖证据。

- [首次构建失败](build1.txt)缺少 generic/resident.rs。补入固定提交的只读提取清单后，[第二次构建](build2.txt)和[原生测试](test2.txt)通过。[首次摘要](freeze.csv)中的 verify.cjs 对应[最初版本](verify-first.cjs.txt)。[首次脚本失败](run.txt)由脚本仅检查标准输出引起，GPU 计数在[标准错误流](35.err.txt)。修正取数后用原始结果[复核](checked.txt)，没有放宽断言。
- 补充命令行参数检查和合成稠密模型测试后，[最终构建](build3.txt)、[原生及集成测试](test3.txt)、[最终程序摘要](final/freeze.csv)、[文本脚本摘要](text.csv)和[全套复跑](final/run.txt)均已保存。首次与最终构建的模型权重一致。
- [静态依赖](dependents.txt)和加载完成时的模块抽样均未发现 CUDA 或外部推理运行时。[4B](modules-4.txt)和[0.6B](modules-06.txt)使用 CPU，[35B](modules-35.txt)加载 aios_dx12.dll、D3D12 与 DXGI。[抽样进程](modules-run.txt)只加载，不发送请求，实际执行计数见上方生成日志。
