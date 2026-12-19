# Windows 推理问句集

先查[实验台账](../EXPERIMENTS.md)了解已有对照、参数和回退原因。结束后将每个试过的方案及结果归档，登记题集号和证据，运行 `node tools/experiments.cjs --check`。无新题号的固定题回归和带宽测试也要单独登记。

每轮在代码和两份 release 程序固定后出新题。首次结果留档，即使运行失败也保留原题和已产生的日志。修复后原集复测单独存放。已有测试盘、VMware 题集和宿主性能题集各自独立。这里记录通过 Windows 宿主服务直接提交 UTF-8 的测试。

## 运行一轮

从仓库根执行。对基线和候选分别构建 `workload.exe` 并保留两份文件。下例沿用本机参数，两份使用完全相同的编译选项、模型和环境。默认命令生成一套新题，四个进程依次运行。将 `$control` 设为本轮已冻结的基线可执行文件路径。

```powershell
$env:RUSTFLAGS='-C target-cpu=native'
$env:AIOS_CPU_THREADS='12'
$env:AIOS_CPU_FORECAST='3'
$env:AIOS_CPU_REPACK='1'
$env:AIOS_CPU_AVX2_ONLY='0'
$env:AIOS_CPU_NO_PIN='0'
$env:AIOS_PINNED='1'
$env:AIOS_DISABLE_GRAPHS=$null
$model=(Resolve-Path './models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf').Path
cargo build --manifest-path aios-inference/Cargo.toml --offline --locked --release --features host --example workload
$candidate=(Resolve-Path 'aios-inference/target/release/examples/workload.exe').Path
$log="docs/benchmark/inference-sets/records/packed-$(Get-Date -Format yyyyMMdd-HHmmss).txt"
./tools/Measure-InferenceSet.ps1 -Control $control -Candidate $candidate -Model $model -Mode packed -OutFile $log
```

- 比较多个后端时按 Packed、Tensor、CPU 顺序串行。不同后端的数值路径可能不同，逐 token 比较限定在同一个后端、同精度的 A/B 内。
- 同一次实验反序复测用 `-SetPath` 指向原 TSV，加 `-Order BAAB`，指定新的 `-OutFile`。每次进程启动默认跑一轮，可用 `-Rounds 2` 重复。用 `node tools/Summarize-InferenceSet.cjs <原日志> [反序日志]` 校验并汇总同一组程序与题集。
- [生成器](../../../tools/New-InferenceSet.cjs) 使用随机种子，按现有档案查重并追加 TSV。重放以留档的 TSV 为准。要验证生成过程，可在独立空目录中按原编号顺序逐个执行 `node <生成器绝对路径> <种子>`，v1 和 v2 原集分别追加 `--v1` 和 `--v2`。对比摘要。禁止把旧集移出正式目录来绕过去重。
- v1 从 20 类中选 16 类，每类两题。v2 扩到 32 类并增加长问和英语表达。v3 从 36 类选 32 类，每类只出一题。题面做 NFKC、大小写、空白和标点归一化去重，并排除相同的场景组合。题库有限，任务模板可重复，近义题仍需人工抽查。耗尽时扩充真实任务和题库。
- 每行记录批次、请求 ID、工作区、输出上限、出题长度类型、场景和原题。长度类型供出题使用。实测短问按含 8 个模板 token 的实际输入少于 24 token 划分，长问为 24 及以上。引擎最多接收 128 **字节**文本，总上下文 128 token，这里的长问不能代表数千 token 的长文。

## 测量和校验

[测试程序](../../../aios-inference/examples/workload.rs) 每轮创建一个新 Service，先用不同工作区的 8 路负载预热，输出上限 8。正式测 4 次单路、2 次双路、2 次四路和 2 次八路，分别含连续请求、长短混合、短题组、较长题组、隔离工作区和同工作区。输出上限按请求设为 16、32、48 或 64。单路请求共用进程和工作区，每条重新提交完整问题，未拼接上一个回答。批次内同时到达。最后另测第 2 道题原工作区的再次提交，单列命中量和结果，缓存可能已淘汰。

每个 `ROW` 依次为轮号、测量批次号、请求 ID、实际输入 token、命中的私有前缀 token、停止原因、批次耗时、请求结束时间、批次前向次数、计算位置数、节约的公共模板位置数、完整输出 token ID、逐 token 时间戳、转义后的输出文本。时间均以批次提交开始为零点，原始单位为微秒。统计包含分词、调度和模型计算，排除加载、预热、输出转文本和写日志。输出上限截断可能造成末尾不完整字符，比较以 ID 为准。

每轮总吞吐用 32 条输出 token 总数除以 10 批耗时之和。首字为每个请求第一个 token 的回调时间。间隔 P95 在请求内计算相邻回调的差，再汇总该轮所有间隔。批量返回会有接近零的间隔。各指标先按轮计算，再取同版本各轮中位数。长短问共享批次，分组只报告时延。进程私有内存每 40 毫秒采样取峰值，工作集取系统峰值计数器，分别按启动取中位数。设备 KV 为显式分配字节数，没有测量整卡显存峰值。

[逐轮记录与结论](../../AIOS-Qwen-workloads-20261216.md)列出测试集、首次原始结果、反序复测和已回退项目。
