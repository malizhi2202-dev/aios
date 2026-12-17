# Tensor 完整前向的隐藏状态与多 token 候选

实验基于 dev 的 fdb3185，使用 Windows x86_64、Rust stable GNU、PowerShell 7、Node.js 和 NVIDIA GPU。所有实验运行在 output 下的独立副本。正式代码、模型、量化、KV、输出头、并发策略和推测槽位预算保持原样。脚本假定从仓库根目录执行，使用新目录防止覆盖历史证据。

## 重放两套测试

```powershell
$run='heads-replay'
$again='heads-replay-transfer'
$dir="output/$run"
$model='models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf'
$rust="$HOME/.rustup/toolchains/stable-x86_64-pc-windows-gnu/bin/rustc.exe"
node tools/hidden-heads/build.cjs $run collect
./tools/hidden-heads/collect.ps1 -Run $run
& $rust --edition 2024 -C target-cpu=native -O tools/hidden-heads/fit.rs -o "$dir/fit.exe"
Push-Location $dir
./fit.exe | Tee-Object fit.txt
Pop-Location
node tools/hidden-heads/index.cjs $run
node tools/hidden-heads/build.cjs $run bench
$env:HEAD_MODE='span'
$env:AIOS_PINNED='1'
$env:AIOS_DISABLE_GRAPHS=$null
Push-Location $dir
./bench.exe "../../$model" tensor ../../docs/benchmark/inference-sets/0012-6ab6fffc0ecde1a9.tsv 1 > smoke.txt 2>smoke.err
Pop-Location
./tools/hidden-heads/run.ps1 -Run $run -SetPath docs/benchmark/inference-sets/0013-4b2bde29a20ec4e2.tsv
New-Item -ItemType Directory -Path "output/$again"
foreach($f in @('bench.exe','heads.bin','suffix.bin')){
  Copy-Item -LiteralPath "$dir/$f" -Destination "output/$again/$f"
}
./tools/hidden-heads/run.ps1 -Run $again -SetPath docs/benchmark/inference-sets/0014-0587194e496b2d77.tsv
$env:AIOS_CPU_THREADS='12'
$env:AIOS_CPU_REPACK='1'
foreach($r in @($run,$again)){
  & ./output/engine-next-1216/verified-target/workload.exe $model tensor (Get-Content "output/$r/set.txt") 1 > "output/$r/control.log" 2> "output/$r/control.err"
  node tools/hidden-heads/summary.cjs $r
  node tools/hidden-heads/diagnostics.cjs $r
  node tools/hidden-heads/report.cjs $r
}
./tools/hidden-heads/verify.ps1 -Run $run
```

可以在生成 bench 后直接使用 [0013 归档](../../docs/benchmark/inference-sets/records/0013-hidden-heads/) 的 heads.bin、suffix.bin 代替采集和训练。完整归档还需要旧题日志和原始采集文件。control 使用原有的未插桩 workload.exe，如需重新构建，应在 fdb3185 的 aios-inference 下使用同样的 RUSTFLAGS 和 Cargo release 参数，另记二进制散列。

全新正式轮次省略第一次 run.ps1 的 -SetPath 参数，生成器按现有目录追加，以 set.txt 为准。此次迁移测试单独执行了一次 `node tools/hidden-heads/transfer.cjs`，再把返回路径交给第二次 run.ps1。transfer1 为本次专用的 32 题，各组内依种子洗牌，已用题不能再次生成。未来独立测试需换题。首次归档执行 `node tools/hidden-heads/archive.cjs $run $run` 及 `node tools/hidden-heads/archive.cjs $again $run`。新目录必须不存在，archive 会逐条对照旧题冒烟、原引擎控制组、测试结果，核对两份程序和权重，再将日志和 SHA-256 清单写入 records。大型隐藏向量和程序只在 output 留本地副本。

## 数据切分与决策

- 0001–0010 的每题只采集通过验证的输出行。记录格式为小端的题号、生成序号、当前 token（均 u32）和 2560 个 f32。按题核对生成 ID，排除预热、重复请求和 EOS。保留后面还有至少两项的 11,483 行，只在同一回答内取标签。0011–0012 的 2,247 行仅供校准。0013 和 0014 在程序及检索库冻结后生成，各模式间无在线共享或更新检索库。所有库数据来自历史合成性能题。
- 完整前向产出已确认的 token t 后，保存产生 t 的那一行的下标。下一次前向覆盖工作区之前，按需回读 10 KiB。两种预测都只使用已确认历史，目标分别是 t 后面的第一、第二个 token。每个请求单独维护行号。再次前向后立即更新或失效。未验证的候选行不会被采入检索库。
- 特征为全向量 RMS 归一化后取偶数维，使用训练集均值和标准差逐维标准化。linear 用 128 个高频类别的两个岭回归头，正则强度 0.15 × 样本量，其他类别的训练标签全零。第一步分数达到 0.20 才提议，第二步另需达到 0.20。分数未经概率校准。
- one、near、span 在同一当前 token 的历史记录里找 1280 位特征符号最接近的一行。相同比例至少 0.74 时分别给出 1、2、2 个候选。span 在比例至少 0.80 时最多给出 7 个。校准日志的近邻是全库检索，实际在线版限制了当前 token，不能直接比较两者的命中率。
- 文本对照 freq 要求至少 4 条记录，首个后继频率至少 45%，前两个后继共同频率至少 30% 才继续提供第二项。ngram 使用同一个历史库，按当前输出末尾最长的 2–8 个 token 查找，长度并列时选最先出现的样本，最多取 7 个后继。不会跨回答读取。
- base 运行已有推测解码。所有新增策略只在原引擎准备填充 Forecast 时尝试替换前几个候选。查找、模式和历史优先级不变，无候选则保留原值。完整模型核验每一步，从首个错误处纠正。原引擎还会学习猜测的后继，替换会改变后续请求内的预测轨迹。新旧首猜在同一步的命中差只衡量直接作用。

## 口径

每次独立进程均加载同样的库，先混合后单路，两次新建服务。输入通过 workload 的 UTF-8 API 提交。预热、装载、额外重复不计入主分。首字为首个输出 token，时间从批次提交前开始。每次吞吐用正式输出量除以所有正式批次墙钟时间之和，两次取算术平均。原始 ROW 格式见[推理题集说明](../../docs/benchmark/inference-sets/README.md)。

TRACE 的负载和批号后依次记录提议数、接受数、可预测机会数、隐藏回读次数、有候选次数、首猜变化次数、给出的 token 数、至少两步的次数、同位置原首猜命中、新首猜命中、纠正、破坏、连续命中两步、回读纳秒、预测总纳秒、完整前向逻辑投影字节、分块重复投影字节。预测总耗时包含回读。base 不统计预测机会。字节计数不含 CPU、激活、嵌入和 KV 流量。

diagnostics.cjs 在出结果后统计正式回答中连续 4 个 token 的窗口曾在训练回答出现的比例。另按每题或整个并发批次配对，用每批两轮平均耗时计算时间比，种子 17713 有放回重采样 10,000 次。区间展示题目构成敏感性，不能代表机器噪声或独立生产流量。此处比值与主表的两轮平均吞吐比可略有不同。
