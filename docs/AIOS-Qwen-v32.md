# AIOS v32 · 单路推测与 QKV 合并投影

2026-12-14 · Windows 主机 · RTX 5070 Laptop GPU · Qwen3-4B-Instruct-2507 Q4_K_M · FP32 KV

[交互图表](AIOS-Qwen-v32.html) · [离线源码包](../logs/qwen-service/aios-inference-v32.crate) · [运行方法](../aios-inference/README.md)

## 128 道普通问答

两版面对相同的 128 个问题。每题重建服务，切换工作区，不复用其他题的对话、KV 或结果。每 32 题重新载入一次模型，按提交到完成累计时间，排除装载和服务初始化。参考来自[本引擎关闭推测时的独立贪心输出](../logs/qwen-service/isolated-v24.ids)，只用于生成后校验。两次交替测试各自覆盖 128 题，合计仍是 128 个不同问题。

每次每版的 8,124 个 token 都与参考相同。v31 需要 5,915 次前向，v32 需要 5,823 次，少了 92 次。每次前向平均生成 1.373 → 1.395 个 token。包括所有来源的已接受候选由 2,212/37,887 升到 2,304/37,262，即 5.84% → 6.18%。分母包括第一次纠正后已经交给模型的候选。3 条请求还各自生成了一个结束符，计入前向，未计入输出长度。

矩阵逻辑读取量由 14.728 TB 减到 14.499 TB，减少约 229 GB（1.56%）。减少量等于 92 × 2,489,934,720 字节。GPU 缓存、实际显存传输和硬件总线占用无法由该计数推断。

[首次计时](../logs/qwen-service/paired-v32/pairs.csv)的吞吐由 142.40 升到 147.43 token/s（+3.53%）。第 33–64 题新版前向少了 23 次，吞吐却由 140.66 降至 137.56。[整卡采样](../logs/qwen-service/paired-v32/gpu.csv)估计这一组核心频率中位数为 2,167 → 1,447 MHz。之后将 Rust 条件判断改写为兼容项目声明版本的语法，重新构建。下表使用最终程序，交换各组新旧运行次序后重测。两个构建的预测计数相同。

[最终程序四组对照](../logs/qwen-service/paired-final-v32/pairs.csv)按题号汇总，吞吐为 token/s，首字和 TPOT 为毫秒。各列均按 v31 → v32 排列。

|题号|输出|吞吐|变化|前向|首字 P50|TPOT P50|核心 MHz 中位数|
|---|---:|---:|---:|---:|---:|---:|---:|
|1–32|2043|146.20 → 155.20|+6.16%|1457 → 1426|12.80 → 13.06|6.65 → 6.14|2197 → 2122|
|33–64|1985|141.36 → 149.43|+5.71%|1456 → 1433|10.04 → 10.02|6.91 → 6.65|2182 → 2010|
|65–96|2048|140.29 → 153.08|+9.12%|1524 → 1463|9.67 → 9.67|7.12 → 6.40|2152 → 2152|
|97–128|2048|144.50 → 149.83|+3.69%|1478 → 1501|9.63 → 9.66|6.84 → 6.62|2190 → 2220|
|全量|8,124|143.06 → 151.86|+6.16%|5,915 → 5,823|—|—|—|

总耗时 56.788 → 53.495 秒，按总输出除以总耗时计算。总耗时除以前向次数约为 9.60 → 9.19 ms，其中包括调度和提交。每组首字延迟变化很小，收益主要出现在后续生成。第 97–128 题即使实际用时下降，前向仍增加了 23 次，说明预测策略对部分问题有负面影响。

[GPU 记录](../logs/qwen-service/paired-final-v32/gpu.csv)每 200 ms 采样。以各进程结束前对应生成时长内忙碌度至少 70% 的样本估计频率，显存频率各组中位数均为 11,001 MHz。两次计时都未锁频。每组每版仅量了一次，不能视为稳定增幅的上下界。

## 改动及取舍

### 在缺少后继时继续预测

[请求内预测表](../aios-inference/src/forecast.rs)原来遇到第一个没有后继记录的 token 就停止向后查找。现在如果该位置保留了上轮的预测，就先沿用它，从下一格恢复查表。遇到已知结束符、自环或没有保留值的缺口仍会停下。只有通过模型因果核验的前缀可以写入已提交的 KV。未增加表大小或窗口宽度，也未引入其他请求的样本。

- [前 16 题筛选](../logs/qwen-service/probe-forecast32.log)中编号 8 是原逻辑，1308 是本次方案，实际窗口均为 8。前向 708 → 697。编号 108–508 尝试采用预填充时对提示词的预测，前向增加到 722–741，已撤回。
- [余下 112 题复验](../logs/qwen-service/hold-forecast32.log)前向 5,207 → 5,126，7,105 个输出 token 逐个一致。仅取消末列补齐的 1108 方案为 5,206 次，未采用。筛选阶段仅用于选择算法，以重新构建后的交替测试报告速度。
- [原逻辑的失败用例](../logs/qwen-service/forecast-red32.log)和[修改后的回归](../logs/qwen-service/forecast-green32.log)覆盖连续两个缺口、保留预测不足、停止符和自环。生产代码没有实验编号。

### 36 层各减少两次内核启动

[CUDA](../aios-inference/src/host/resident.cu) 和 [Rust 调用](../aios-inference/src/host/resident.rs)把 1–8 个输入位置的三次 Q、K、V 投影合并为一个含 384 个线程块的网格。按块编号，前 64 块算 V，接着 256 块算 Q，最后 64 块算 K。使用同一份打包激活，分别写到原有位置，旋转位置编码无需额外搬运。一次符合条件的前向从 108 个 QKV 内核减少到 36 个。在 CUDA Graph 中减少的是图内节点，主机仍可一次重放整张图。

- 保留每层原有的 V 权重类型，Q4_K_M 本来就包含 Q4_K 和 Q6_K 张量。仅对单个 8 列分块中的整数权重使用流式缓存提示，保留激活复用。独立 Q6_K 投影和窄词表头每次展开两个超块。更宽分块和另行转换精度的层不走这条 QKV 路径。
- [按矩阵筛选](../logs/qwen-service/narrow-probe32.log)将各候选与双分块投影前 8 列作逐位对照。6 轮中位数，9728 输入、2560 输出的 Q6_K 层合计从 1,323 降至 1,183 微秒（编号 0 → 6）。同一选择对 2560 输入、9728 输出的 Q4_K 层却由 3,411 增至 3,512 微秒，所以 Q4_K 保留不展开的路径。微基准在图外单独运行。
- [合并投影筛选](../logs/qwen-service/qkv-probe32.log)比较按序、先放 V 和交错排列等方案。[交付内核复测](../logs/qwen-service/qkv-final32.log)在同一进程逐轮交换顺序，每轮重复 16 次，预热后 10 轮。8 列上 36 层 QKV 合计中位数为 1.552 → 1.047 ms，下降 32.5%。这是局部耗时，不能直接用于整段生成。[回归测试](../aios-inference/src/host/verify_tensor.rs)在两种 V 布局上核对 1–8 列全部浮点位和末尾填充区。

## 并发与显存

[新版](../logs/qwen-service/decode-v32.log)从 1 路测到 128 路，[旧版](../logs/qwen-service/decode-control-v32.log)从 128 路反向测到 1 路。各档预热一次，下面给出三轮中位数。1 路每轮顺序处理前 8 道题，8 路同时处理这 8 题。每版正式计时的 1,152 份回答、72,882 个输出 token 全部符合本引擎独立贪心参考。速度单位为 token/s，延迟为毫秒，频率为 MHz。

|路数|总吞吐 v31 → v32|变化|新版每路|首字 P50|新版首字 P95|新版 TPOT P50|新版间隔 P95|核心频率中位数|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1|150.86 → 155.92|+3.35%|155.92|13.00 → 12.93|14.73|6.11|9.46|2220 → 2291|
|8|771.31 → 809.69|+4.98%|101.21|33.98 → 34.04|34.05|9.28|9.82|2208.5 → 2182|
|64|2166.77 → 2219.74|+2.44%|34.68|232.35 → 215.29|266.77|25.12|27.37|1710 → 1728.5|
|80|2367.28 → 2390.78|+0.99%|29.89|261.42 → 253.73|294.34|29.30|32.06|1702.5 → 1773.5|
|96|2345.44 → 2356.12|+0.46%|24.54|336.21 → 336.29|388.76|35.13|39.31|1702 → 1702|
|128|2460.87 → 2515.33|+2.21%|19.65|420.81 → 423.42|423.46|44.51|47.95|1725 → 1792|

128 路前向均为 71 次，未提交推测候选。新版的窄投影也没有覆盖整个宽批次。高并发结果主要用于检查回退。运行批次和[GPU 频率](../logs/qwen-service/high32.csv)存在差异，不能把小幅变化都归因于代码。

128 路时权重仍占 2,490,719,104 字节，FP32 KV 池分配 3,356,983,296 字节。新版该档忙碌样本的整卡显存峰值 5994 MiB，约占可见的 8,151 MiB 的 73.54%。这个数包含其他进程和已分配但未写满的页。采样取每档开始到结束期间 GPU 忙碌度高于 70% 的记录，含预热，间隔 200 ms。该档 GPU 忙碌度中位数 98%，这不能证明显存或内存带宽达到 90%。

[最终 GPU 回归](../logs/qwen-service/gpu-tests-v32.log) 20 项全部通过，核对 29,411,776 个投影值，最坏相对 L2 误差 0.00000017。该次 QKV 局部对照重测为 1.543 → 1.038 ms。另一个逐矩阵探针的纯读中位数为 320.60 GB/s，1 列和 8 列投影按权重字节数估算为 307.38 和 279.41 GB/s，相当于纯读探针的 95.88% 和 87.15%。这个探针单独启动各矩阵，不包含 QKV 合并、注意力或图重放，也没有测物理 DRAM 事务。单路推测通常用 8 列。

## 同机存档与验收差距

[固定问题首轮](../logs/qwen-service/whole-v32.log)单路关闭推测 101.28、开启 155.66 token/s。先前 [v31 的单独计时](../logs/qwen-service/whole-v31-final.log)为 158.21。由于这两次的时间和 GPU 状态不同，随后使用同一题和同一入口连续交替复测。每次独立装载，预热后在同一进程交替开启和关闭推测。表中列出开启后的全部单路速度和中位数，单位为 token/s。

按顺序运行 [v31 第一次](../logs/qwen-service/fixed32-1.log)、[v32 第一次](../logs/qwen-service/fixed32-2.log)、[v32 第二次](../logs/qwen-service/fixed32-3.log)、[v31 第二次](../logs/qwen-service/fixed32-4.log)。[程序信息](../logs/qwen-service/fixed32-sync.csv) · [整卡采样](../logs/qwen-service/fixed32.csv)

|版本|单路各轮|单路中位数|生成 64 个 token 的前向次数|8 路总吞吐中位数|
|---|---|---:|---:|---:|
|v31|158.71、149.76、158.05、158.59、147.62、158.59|158.32|44|757.05|
|v32|154.48、156.03、156.25、152.80、155.94、155.86|155.90|41|640.98|

这组交替复测中 v32 单路下降 1.53%，8 路下降 15.33%，与宽服务单独测试的方向相反。上述四个进程各自忙碌样本的整卡功耗中位数分别为 64.78、43.73、44.62、65.50 W，显存频率中位数分别为 11,001、9,001、9,001、11,001 MHz。采样覆盖整个进程中的两种并发档和推测开关，不能分配给其中单个请求。两版没有锁定相同的工作频率。

再把经过哈希核对的两个程序以相同文件名放在独立目录里，反向执行 [v32](../logs/qwen-service/matched32-1.log)、[v31](../logs/qwen-service/matched32-2.log)、[v31](../logs/qwen-service/matched32-3.log)、[v32](../logs/qwen-service/matched32-4.log)。[程序哈希和时间](../logs/qwen-service/matched32-sync.csv)与[整卡记录](../logs/qwen-service/matched32.csv)显示四个进程的忙碌样本功耗中位数分别为 43.42、43.37、45.10、43.50 W，核心频率中位数为 1,455、1,455、1,447、1,455 MHz，显存频率中位数都为 9,001 MHz。

|版本|单路各轮|单路中位数|前向次数|8 路总吞吐中位数|
|---|---|---:|---:|---:|
|v31|135.21、136.89、136.73、133.76、136.58、136.90|136.66|44|608.98|
|v32|177.72、156.99、156.94、153.76、156.86、140.67|156.90|41|640.50|

在第二组较接近的功耗下，固定题单路约提升 14.81%，8 路提升 5.18%。两个测试同时改变顺序和文件名，频率也在变化，不能认定文件名是原因，也不能断言所有功耗条件下都能提速。

- 固定单题两组每版共 12 次都与 [llama.cpp 同机存档](../logs/qwen-service/whole/llama-trials-1.log)输出相同。v32 两组分别约为存档 99.47 的 1.57 和 1.58 倍。两倍需要 198.94 token/s。按两组中位吞吐折算，生成 64 个 token 分别需要约 410.5、407.9 ms，须压到 321.7 ms。维持 41 次前向时，包含预填充和调度的每次平均成本需低于 7.85 ms。旧存档包含本机 HTTP 开销，AIOS 为进程内。128 题没有同负载的外部存档，不能套用该倍数。
- 普通 8 路在本引擎开关推测之间相同，与外部存档每次仅 18/24 相同。审计记录的首处分歧为第 2 题第 24 个 token 和第 6 题第 62 个 token，参考 token 在这两处都排第二。不能按输出相同来验收。
- [规律数字序列](../logs/qwen-service/score-v32.md)单路 681.21、8 路 1,894.16 token/s，分别为各自存档的 7.18 和 3.07 倍。该负载的规律不适用于一般对话。8 路低于上轮的 2,026.77。
- 普通单路 2 倍、整体 4 倍、资源及带宽 90% 的门槛保持原样，均未验收。vLLM 和 SGLang 既有换算使用不同硬件、上下文和精度，仍不能作为实测胜出依据。

## 复现

同一台主机上的离线构建，沿用原始模型和参考文件。[初次构建记录](../logs/qwen-service/paired-v32/hashes.csv)和[最终构建记录](../logs/qwen-service/paired-final-v32/hashes.csv)保留对照程序、候选程序和参考文件的哈希。以下示例使用最终构建，保留新目录名以免覆盖原始测量。

```powershell
Set-Location 'D:/ai/aios/aios-inference'
$env:RUSTFLAGS = '-C target-feature=+avx2'
$model = (Resolve-Path '../models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf').Path
$log = (Resolve-Path '../logs/qwen-service').Path
$ids = "$log/isolated-v24.ids"
$env:AIOS_QWEN_FILE = $model
$env:AIOS_AUDIT = $log
cargo build --offline --release --features host --examples
$scale = './target/release/examples/scale.exe'
$old = "$log/control-v31.exe"
& ../tools/Compare-AiosDecode.ps1 -Model $model -Reference $ids -Control $old -Candidate $scale -SweepSize 32 -Offsets @(32,0,96,64) -OutDir "$log/check-$(Get-Date -Format yyyyMMdd-HHmmss)"
& $scale $model --decode $ids 1,8,64,80,96,128 3 fp32
& $old $model --decode $ids 128,96,80,64,8,1 3 fp32
$prev = "$log/ablation-v31.exe"
$current = './target/release/examples/ablation.exe'
foreach ($bin in @($prev,$current,$current,$prev)) {
    & $bin $model "$log/whole"
    if ($LASTEXITCODE) { throw 'ablation failed' }
}
cargo test --offline --no-default-features
cargo test --offline --features host --all-targets
cargo test --offline --release --features host --lib host::gpu:: -- --ignored --nocapture --test-threads=1
```

## 交付记录

[无标准库](../logs/qwen-service/no-std-v32.log) 29 项、[主机](../logs/qwen-service/host-all-v32.log) 42 项、[桌面共享代码](../logs/qwen-service/desktop-shared-v32.log) 31 项测试通过。不同套件包含重复覆盖。Rust 格式检查和[离线包编译验证](../logs/qwen-service/package-v32.log)通过。源码、示例和说明共 37 个文件哈希与包内一致。仍有 Cargo 发布元数据缺失及桌面测试的未使用方法、功能条件警告。未捆绑模型、未发布、未更换 VMware 镜像。编译 CUDA 使用本地 NVRTC，性能测试只运行自研引擎。

|交付物|SHA-256|
|---|---|
|最终 scale.exe|`695E99D441719B06E8FA8A6A454C4E5E22F94D0BD1A7016F6C5D7D06E062DB1E`|
|最终 ablation.exe|`39D4B59FC9267F06D5EAF1BB1E715ACC9429917ABD5B7CCD663BD9F8882092B6`|
|resident.ptx|`C59FB19912F0B039C297D27672C2EDAC7CE42F1E8B3C0572A0FAD7FC97089DA7`|
|离线源码包|`0487A244CB20AD0CDB2CDE48939710526645B96676DEFAD5F2E2B92F663B59EC`|

## CPU 路径补测 · 2026-12-14

上文 128 题单路和 1–128 路吞吐都使用 **Windows 主机的 CUDA Tensor 后端**。CPU 负责请求调度、分词及候选生成等工作。v32 合并的 QKV 投影和流式读取位于 CUDA 内核中。预测表查找写在 Rust 中，但[调度器](../aios-inference/src/service.rs)只在宽路径使用这项推测，主机的 [CPU 模式](../aios-inference/src/host/mod.rs)走窄路径。上述 GPU 跑分不能代表 CPU 提速。

- [早期主机单核对照](../logs/q4-comparison/REPORT.md)在 Ryzen 9 8945HX 上固定一个逻辑核，使用同一模型，数字序列输入 24、输出 64 个 token。首字后解码中位数为 SSE2 3.32、AVX2 4.88、AVX-512 VNNI 4.39 token/s。AVX2 较 SSE2 提升约 47%。同题 llama.cpp 低内存配置存档为 8.66 token/s。这个历史对照与下面的中文问答负载不同。
- [CPU 与 GPU 分行](AIOS-Qwen-hybrid.md)和[分层读取](../logs/qwen-service/tier-final.log)已有独立实验。v32 的常驻 Tensor 跑分未使用这些分工策略。
- [AIOS 来宾入口](../desktop-c/user/qwen/mod.rs)通过共用的 Rust `Engine::respond` 调用 CPU。本次没有启动或替换 VMware 镜像，也未在来宾中测量 AVX2。
- [纯 CPU 算术检查](../logs/qwen-service/cpu-smoke-v32.log)用原有的 `accept.exe` 验证 23 × 7，输出为 161。GPU 投影行数与显存权重字节数均为零。

### 主机纯 CPU 中文问答

使用[独立计时程序](../logs/qwen-service/host-cpu32.rs)链接原版 v32 Rust 库，编译开启 AVX2，选择 `Policy::Cpu`，显存预算为 0。CPU 矩阵投影按行顺序计算，没有多核并行切分，也没有绑定逻辑核。权重为 Q4_K_M，KV 为 FP32。沿用固定题“为什么白天的天空是蓝色的？”，输入 16 个 token。先生成 8 个 token 预热，每轮重建服务，无跨轮前缀或对话复用。计时从提交开始，排除装载模型和新建服务。解码速度按首字后 63 个间隔计算，全程吞吐按 64 个 token 除以提交到结束的时长计算。

[原始记录](../logs/qwen-service/host-cpu32.log)

|轮次|首字（秒）|总耗时（秒）|首字后解码（token/s）|全程吞吐（token/s）|
|---|---:|---:|---:|---:|
|1|2.703|16.587|4.537|3.858|
|2|3.000|16.953|4.515|3.775|
|3|2.724|16.666|4.518|3.840|
|中位数|2.724|16.666|4.518|3.840|

三轮输出完全一致，且与[本引擎 GPU 贪心参考](../logs/qwen-service/isolated-v24.ids)第 1 题的 64 个 token 全部相同。每轮 CPU 处理 102,103,288 个投影行，GPU 为零。每轮宽路径预测数为零，其他候选 4 个，接受 0 个。这个结果只用于建立主机 CPU 的单题基线，没有比较不同 CPU 版本或测试多核扩展性。未重新运行第三方推理引擎。

在上文相同工作目录、工具链和 `$env:RUSTFLAGS` 下复测，计时程序在源码包外，未改动已归档引擎。

```powershell
cargo build --offline --release --features host --lib --example accept
& ./target/release/examples/accept.exe $model cpu
$deps = @(Get-ChildItem -Path 'target/release/build/*/*/out' -Directory | ForEach-Object { "-Ldependency=$($_.FullName)" })
rustc --edition 2024 -C opt-level=3 -C panic=abort -C target-feature=+avx2 --crate-name host_cpu32 --extern aios_inference=target/release/libaios_inference.rlib @deps "$log/host-cpu32.rs" -o "$log/host-cpu32.exe"
& "$log/host-cpu32.exe" $model $ids
```
