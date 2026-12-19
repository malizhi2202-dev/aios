# 20261218 宿主 CPU 通用推理能力合并

已合入主库，优化组合实验保留。dev 354721f 工作区。基线为 [0025](../../../../tools/cpu-tiles/README.md) 的 Q4/Q6 实验内核和 [0028](../../inference-sets/records/0028-qwen4-mtp/README.md) 的 Q8_0 可执行程序 f37e976eceb4。合并到 host 库，分别核查内核、模型专属小导引生成、前缀状态边界、精度及调度。纯 CPU，禁止把并发吞吐或未验证预测算作单路输出。

在 aios-inference 下运行 `cargo test --offline --no-default-features`，`cargo test --offline --features host --lib` 的 CPU 子集及 `cargo test --offline --features host --example qwen4`。native 版使用 `$env:RUSTFLAGS='-C target-cpu=native'` 和 `cargo build --offline --release --features host --example qwen4`。调试冒烟、导引校准命令与结果在下文逐项记录。运行新题时另建题号目录，冻结后出题。保留历史程序和缓存。

## CORE-GUIDE

只用 [12 条独立校准提示](calibration.tsv) 运行原 Q8_0 主模型，每条最多 48 个自由生成 token，无 MTP。隐状态使用混合前四分支输出，标签为下一个已确认 ID 之后的贪心 ID。训练符号投影原型分类器。未读取评测集作训练样本。校准在生成新题前完成。初次编译 sha2 无 std::io::Write，改分块 update 后通过。

```powershell
$d='docs/benchmark/records/cpu-common-20261218'
$bin='output/common-cpu-v1'
$env:AIOS_QWEN4_EXE="$bin/trainer.exe"
$env:AIOS_Q4_THREADS='8'

node tools/qwen4-cpu.cjs "--set=$d/calibration.tsv" 48 88 "--fit-guide=$bin/guide.bin"
```

[35B 校准](train.txt)和[散列](guide-hashes.json)。训练产生 522 个类别，73164 字节。训练与评测分离，固定校准提示只负责生成训练样本，模型内无题目或文本检索。

## CORE-TILES 及跨模型检查

从 0025 工作副本合并 CPU、transposed 内核、峰值量化和 GenericModel 批量路径。移除其绑定 4B 偏移量的表和实验采样驱动。通用 GGUF 适配器按实际隐藏维度和词表大小生成同格式分类器。固定 0025 已分词历史输入前四条仅作 GGUF 校准，随后 12 条用于等价性回归。每条取 8 个输出，不测吞吐。分别执行 `guide.exe fit MODEL gguf-fit.tsv GUIDE` 和 `guide.exe check MODEL gguf-check.tsv GUIDE`，8 线程，FP16 KV，AIOS_CPU_BATCH=16，AIOS_CPU_TILE_MODE=matrix。对比单路、引导验证和并发输出。另用独立 FFN 流式开关和共享策略做分支诊断。库测试用 `cargo test --offline --release --features host --lib -- host::guide host::qwen4 host::q8 host::adaptive host::transposed host::generic --test-threads=1`。

## CORE-PREFIX、CORE-STATE、CORE-POLICY

固定 [0028](../../inference-sets/0028-ab2719ab4a88b21a.tsv) 前两条作为冒烟输入，取原上限。第 1 次完整预填充，第 2 次核对共享模板、导引预测、主模型拒绝回退及双位置输出。原程序为 output/q8-mtp-0028/frozen.exe。整数重排仅用于草稿头，主模型保留 FP32 激活。另用 AIOS_CPU_KV=fp16 做独立精度探针，不计为等价提速。

```powershell
$d='docs/benchmark/records/cpu-common-20261218'; $bin='output/common-cpu-v1'; $env:AIOS_Q4_THREADS='8'; $env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'; $env:AIOS_CPU_GUIDE='output/common-cpu-v1/guide.bin'; $env:AIOS_CPU_HEADER='1'; $env:AIOS_CPU_PACK_DRAFT='1'; $env:AIOS_CPU_ADAPT='1'; $env:AIOS_CPU_KV='fp32'; 
node tools/qwen4-cpu.cjs "--set=$d/smoke.tsv" 64 88
```

[主库初次构建](build.txt)和 [native 20 项测试](native.txt)通过。[0.6B 训练](Qwen3-0.6B-fit.txt)与[回归](Qwen3-0.6B-check.txt)的隐藏宽度 1024，197 个重排矩阵，75 类，送验 32 采纳 30。[4B 训练](Qwen3-4B-Instruct-2507-fit.txt)与[回归](Qwen3-4B-Instruct-2507-check.txt)为 2560、253、92、送验 4 采纳 3。每模型 12 条 96 个固定长度 ID，一路、导引和并发结果一致，未测吞吐。GGUF 对应 [程序 SHA256](gguf-sha.txt)，模型名见日志文件名，根目录 models 下加 -Q4_K_M.gguf。使用 [前四条](gguf-fit.tsv) 和 [后十二条](gguf-check.tsv) 两个文件，校准和检查不混用。矩阵级选择在两模型各完成 112、144 次选择。

[35B 冒烟 SHA256](smoke-sha.txt) · [FP32](fp32.txt) · [FP16](fp16.txt) · [逐输出](kv-compare.json)。两题共 80 个 ID 相同，两侧各命中模板 15 个位置，小导引 11 次有候选，3 次送验均通过。两次分别 8.827 和 9.528 t/s。FP16 只改变目标层 KV，草稿层和循环状态保持 FP32。短题不足以判定精度及收益，主对照保持 FP32。Q8_0 草稿输出矩阵预重排 40960 行，VNNI 仅在具备所需 ISA 时启用。专家权重缓存与用户会话隔离。

[共享解包](gguf-share.txt)和[流式 FFN](gguf-stream.txt)各用上述 0.6B 文件运行 check，前者 AIOS_CPU_TILE_MODE=share，后者 off 且 AIOS_CPU_FFN_PIPE=stream，均为 12 题 96 ID 通过。另加矩阵选择共享计时策略后以 [最终版摘要](merged-sha.txt) 构建，增加 AIOS_CPU_TILE_MODE=matrix 和 AIOS_CPU_EXPERT_MIB=11220。导引拒绝时不提交候选状态。整数 VNNI 激活和 16 行预重排只作用于草稿投影，原目标权重维持 Q8_0。GGUF 额外接入按连续验证成功率伸缩的 1/3/7 步预测深度，Qwen4 的回退仅支持 1 个草稿。各功能按矩阵类型和位置数选择，旧 4B 的固定偏移表以及依赖它的驱动不直接复制。

## CORE-ROUTE

主库合并后继续诊断等待。0029 初测等待达 20.12 ms/确认输出。保留 88 × 40 总槽数、同一确认方式和全部 0029 候选参数。在进程内按各层真路由收集复用距离，通过动态规划分配缓存槽，旧内容优先复用，配置 AIOS_CPU_REBALANCE=1。先运行相同的历史 256 token 单题，以 0029 的 sustained.txt 为关闭对照，只计作诊断。若未稳定改善则默认关闭。

在 0029 合并配置下同时重复关闭对照，查同一版顺序与波动。每 128 步统计一次，分组 8，每层至少留一组。先执行上面的 native 构建，再从仓库根目录运行以下命令。

```powershell
$d='docs/benchmark/inference-sets/records/0029-cpu-common'
$set='docs/benchmark/inference-sets/0029-135e4c238868142b.tsv'
$env:AIOS_Q4_BUFFERED=$null
$env:AIOS_CPU_NO_PIN=$null
$env:AIOS_Q4_THREADS='8'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_CPU_GUIDE='output/common-cpu-v1/guide.bin'
$env:AIOS_CPU_HEADER='1'
$env:AIOS_CPU_PACK_DRAFT='1'
$env:AIOS_CPU_ADAPT='1'
$env:AIOS_CPU_KV='fp32'
$env:AIOS_CPU_TILE_MODE='matrix'
$env:AIOS_CPU_EXPERT_MIB='11220'
$env:AIOS_QWEN4_EXE='output/common-cpu-v1/merged.exe'
$d='docs/benchmark/records/cpu-common-20261218'
$bin='output/common-cpu-v1'
$env:AIOS_QWEN4_EXE="$bin/route.exe"
Copy-Item aios-inference/target/release/examples/qwen4.exe $env:AIOS_QWEN4_EXE
Get-FileHash $env:AIOS_QWEN4_EXE | Select-Object -ExpandProperty Hash > "$d/route-sha.txt"
foreach($opt in '0','1'){$env:AIOS_CPU_REBALANCE=$opt
node tools/qwen4-cpu.cjs '请用四段话给中学生介绍计算机的内存、硬盘、处理器和缓存是怎样配合的。每段给一个具体例子。' 256 88 *> "$d/route$opt.txt"
if($LASTEXITCODE){Get-Content "$d/route$opt.txt" -Tail 12;exit 1}
node tools/qwen4-compare.cjs docs/benchmark/inference-sets/records/0029-cpu-common/sustained.txt "$d/route$opt.txt" > "$d/route$opt-check.json"
Get-Content "$d/route$opt-check.json" -First 15
Get-Content "$d/route$opt.txt"|Select-String '^tuner_keys'}
```

## CORE-GUIDE 和 CORE-TILES 复测

按最终 native 构建增加 --example guide，重新生成 0.6B 导引检查一致性，使用原始导引验证动态链。

```powershell
$d='docs/benchmark/records/cpu-common-20261218'
$bin='output/common-cpu-v1'
$exe='aios-inference/target/release/examples/guide.exe'
Get-FileHash $exe | Select-Object -ExpandProperty Hash > "$d/guide-final-sha.txt"
node tools/cpu-prepare.cjs models/Qwen3-0.6B-Q4_K_M.gguf "$d/gguf-fit.tsv" "$bin/redo06.bin" *> "$d/prepare06.txt"
Get-Content "$d/prepare06.txt" -Tail 4;Get-FileHash "$bin/redo06.bin","$bin/Qwen3-0.6B.bin" |Select-Object -ExpandProperty Hash | Tee-Object -FilePath "$d/repeat-hashes.txt"
$env:AIOS_CPU_BATCH='16'
$env:AIOS_CPU_TILE_MODE='matrix'
foreach($name in 'Qwen3-0.6B','Qwen3-4B-Instruct-2507'){& $exe check "models/$name-Q4_K_M.gguf" "$d/gguf-check.tsv" "$bin/$name.bin" *> "$d/$name-final.txt";Get-Content "$d/$name-final.txt" -Tail 4}
```

[导引程序 SHA](guide-final-sha.txt) · [统一准备入口](prepare06.txt) · [两次 SHA](repeat-hashes.txt) · [0.6B](Qwen3-0.6B-final.txt) · [4B](Qwen3-4B-Instruct-2507-final.txt)。0.6B 重训文件与原文件逐字节一致。分别验证 32/4 个位置，采纳 30/3 个。每个模型单路普通、导引、并发 96 ID 相同。未证明长链频繁触发。

[主库两题](merged.txt)与[对照](merged-check.json)共 80 ID 一致，238 键累计 367 次判定，44 个键最后选用了备选并行度。[分配实验程序](route-sha.txt)及[构建](route-build.txt)对应 [23 项 CPU 测试](final-native.txt)。[关闭](route0.txt)和[开启](route1.txt)相对 0029 固定长题[逐 ID 关闭](route0-check.json)和[逐 ID 开启](route1-check.json)均无变化。统计 pos ≥ 50 的 255 个后续 ID，均采纳 78/107。迁移 136 槽后，未命中总数 5876 → 5733，显式等待 2139.663 → 2060.990 ms，生成 9.129 → 9.247 t/s。仍慢于 0029 初次的 9.425，单题收益小于重复波动，默认关闭。

## CORE-EXPAND 与最终检查

将 4B 两种固定 FFN 形状改为读取实际矩阵行数。仅对重新打包的稠密 Q4 非 tiled 矩阵启用可选展开缓存，流式量化与普通量化共享峰值后的同一内核。AIOS_CPU_FFN_PIPE=all 选择缓存、按宽度分块和流式融合，关掉矩阵在线选择。增加的驻留内存和速度未量化，默认关。复查前述 12 题和各批量宽度，比较框架内输出并与旧日志交叉核对。

```powershell
$d='docs/benchmark/records/cpu-common-20261218'
$bin='output/common-cpu-v1'
$exe='aios-inference/target/release/examples/guide.exe'
Get-FileHash $exe,aios-inference/target/release/examples/qwen4.exe |Format-List > "$d/release-sha.txt";$env:AIOS_CPU_BATCH='16';foreach($mode in 'matrix','all'){$env:AIOS_CPU_TILE_MODE=if($mode -eq 'all'){'off'}else{'matrix'};$env:AIOS_CPU_FFN_PIPE=if($mode -eq 'all'){'all'}else{'base'}
foreach($name in 'Qwen3-0.6B','Qwen3-4B-Instruct-2507'){& $exe check "models/$name-Q4_K_M.gguf" "$d/gguf-check.tsv" "$bin/$name.bin" *> "$d/$name-$mode.txt";Get-Content "$d/$name-$mode.txt" -Tail 2;if($LASTEXITCODE){exit 1}}}
$env:RUSTFLAGS='-C target-cpu=native';cargo test --manifest-path aios-inference/Cargo.toml --offline --release --features host --lib -- host::transposed::pipe_exact --nocapture *> "$d/pipe.txt";Get-Content "$d/pipe.txt" -Tail 7
```

以关闭 CORE-ROUTE 的最终程序复查 CORE-POLICY 原两题，比较分配代码合入前的 80 个 ID。

```powershell
$d='docs/benchmark/inference-sets/records/0029-cpu-common'
$set='docs/benchmark/inference-sets/0029-135e4c238868142b.tsv'
$env:AIOS_Q4_BUFFERED=$null
$env:AIOS_CPU_NO_PIN=$null
$env:AIOS_Q4_THREADS='8'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_CPU_GUIDE='output/common-cpu-v1/guide.bin'
$env:AIOS_CPU_HEADER='1'
$env:AIOS_CPU_PACK_DRAFT='1'
$env:AIOS_CPU_ADAPT='1'
$env:AIOS_CPU_KV='fp32'
$env:AIOS_CPU_TILE_MODE='matrix'
$env:AIOS_CPU_EXPERT_MIB='11220'
$env:AIOS_QWEN4_EXE='output/common-cpu-v1/merged.exe'
$d='docs/benchmark/records/cpu-common-20261218'
$bin='output/common-cpu-v1'
$env:AIOS_QWEN4_EXE='aios-inference/target/release/examples/qwen4.exe';node tools/qwen4-cpu.cjs "--set=$d/smoke.tsv" 64 88 *> "$d/release-smoke.txt"
if($LASTEXITCODE){Get-Content "$d/release-smoke.txt" -Tail 6;exit 1}
node tools/qwen4-compare.cjs "$d/merged.txt" "$d/release-smoke.txt" > "$d/release-check.json";Get-Content "$d/release-check.json" -First 15;Get-Content "$d/release-smoke.txt"|Select-String '^(loaded_ms|tuner_keys)'
```

[最终编译](final-build.txt)和[程序 SHA](release-sha.txt)。[0.6B matrix](Qwen3-0.6B-matrix.txt)、[4B matrix](Qwen3-4B-Instruct-2507-matrix.txt)、[0.6B all](Qwen3-0.6B-all.txt)和[4B all](Qwen3-4B-Instruct-2507-all.txt)各 96 ID 对应旧版 check 一致，各自单路、导引、并发一致。[内核测试](pipe.txt) flags=7、宽度 1–64 通过。展开缓存增加权重占用，未作速度结论。最终程序 0b3321c81e0c 的[35B 冒烟](release-smoke.txt)与[逐 ID](release-check.json)显示 80 ID 一致。运行 0029 的冻结版是 4aa7d0e1a4d8，非这次复测程序。

## CORE-LONG

单独用最后编译的主库复核建议的 MTP 加模板配置。进程只有一题，无模板命中。采用 0028 固定长题，测单路首字后 255 步。此处只验证输出及观察持续解码，不据此选参。

```powershell
$d='docs/benchmark/records/cpu-common-20261218'
$bin='output/common-cpu-v1'
$env:AIOS_Q4_THREADS='8'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_CPU_HEADER='1'
$env:AIOS_CPU_KV='fp32'
$env:AIOS_CPU_GUIDE=$null
$env:AIOS_CPU_TILE_MODE=$null
$env:AIOS_CPU_PACK_DRAFT=$null
$env:AIOS_CPU_ADAPT=$null
$env:AIOS_CPU_REBALANCE=$null
$env:AIOS_QWEN4_EXE='aios-inference/target/release/examples/qwen4.exe'
node tools/qwen4-cpu.cjs '请用四段话给中学生介绍计算机的内存、硬盘、处理器和缓存是怎样配合的。每段给一个具体例子。' 256 88 *> "$d/release-long.txt"
node tools/qwen4-compare.cjs docs/benchmark/records/qwen4-pair-20261218/spec-pipe.txt "$d/release-long.txt" > "$d/release-long-check.json"
Get-Content "$d/release-long-check.json" -First 15;Get-Content "$d/release-long.txt" -First 1
```

## 构建与检查

在新 PowerShell 窗口从仓库根目录执行，先用默认 CPU 配置，再切换 native。

```powershell
$d='docs/benchmark/records/cpu-common-20261218'
$bin='output/common-cpu-v1'
$out=(Resolve-Path $d).Path
Set-Location aios-inference
cargo test --offline --no-default-features *> "$out/no-default.txt"
Get-Content "$out/no-default.txt"|Select-String 'error|test result:'
cargo check --offline --all-targets --features host *> "$out/all-targets.txt"
Get-Content "$out/all-targets.txt" -Tail 9
cargo test --offline --features host --lib -- host::guide host::qwen4 host::q8 host::adaptive host::transposed host::generic host::reuse host::cpu --test-threads=1 *> "$out/portable.txt"
Get-Content "$out/portable.txt" -Tail 6
$env:RUSTFLAGS='-C target-cpu=native'
cargo build --offline --release --features host --example qwen4 --example guide *> "$out/final-build.txt"
Get-Content "$out/final-build.txt" -Tail 6
if($LASTEXITCODE){exit 1};cargo test --offline --release --features host --lib -- host::guide host::qwen4 host::q8 host::adaptive host::transposed host::generic host::reuse host::cpu --test-threads=1 *> "$out/native-checked.txt";Get-Content "$out/native-checked.txt" -Tail 8;cargo test --offline --release --features host --example qwen4 *> "$out/example.txt";Get-Content "$out/example.txt" -Tail 4
```

[无默认特性](no-default.txt) 34 项、[普通 host CPU 子集](portable.txt) 22 项、[native CPU 子集](native-checked.txt) 23 项全部通过。[all-targets 检查](all-targets.txt)通过，[例程测试入口](example.txt)仅验证编译，实际测试位于 host 库。未运行 GPU、来宾和工作台服务。35B 的正式 32 题及取舍在 [0029](../../inference-sets/records/0029-cpu-common/README.md)。公共前缀适合连续请求。其它可选算法均需按模型和负载复测，特别是 Q8 单路没有直接使用 Q4 广批次的 FFN 内核。下一步固定同一条预取轨迹，分别测矩阵调度、草稿头和小导引，分离读等待与算力瓶颈。

CORE-LONG [原始记录](release-long.txt)和[逐 ID](release-long-check.json)与 0028 的 256 个输出相同。最终主库仅原生 MTP 和公共模板，首字后 255 步 28.673213 秒，8.893 t/s。历史同题 8.555，0029 全组合 9.425。重复运行波动较大，不能将这些差值归因于模板，三组均未到 10.5 或 15 t/s。
