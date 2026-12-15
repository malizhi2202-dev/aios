# AIOS v31 · 单路推测、权重存储与注意力

2026-12-14 · Windows 主机 · RTX 5070 Laptop GPU · Qwen3-4B-Instruct-2507 Q4_K_M · 默认 FP32 KV

[交互图表](AIOS-Qwen-v31.html) · [源码包](../logs/qwen-service/aios-inference-v31.crate) · [运行与检查方法](../aios-inference/README.md)

## 128 题单路冷启动

[四组交替计时](../logs/qwen-service/final-paired-v31/pairs.csv)使用[同一份逐 token 参考](../logs/qwen-service/isolated-v24.ids)，先旧后新、先新后旧轮换。每组 32 道题，两个程序依次独立装载权重。每题重建服务，在不同工作区顺序解码，计入提交、输入处理和生成。计时不包括模型装载和服务初始化。参考文件仅用于生成后校验。两版各 8,124 个 token 与独立贪心结果完全相同。

|题号|输出 token|v30 token/s|v31 token/s|前向次数|接受的候选|核心 MHz 中位数|
|---|---:|---:|---:|---:|---:|---:|
|1–32|2043|145.08|145.63|1455 → 1457|589 → 587|2115 → 2220|
|33–64|1985|140.21|142.53|1480 → 1456|507 → 531|2205 → 2205|
|65–96|2048|140.65|141.47|1530 → 1524|518 → 524|2133.5 → 2182|
|97–128|2048|134.25|135.91|1503 → 1478|545 → 570|1912 → 2145|
|全部|8,124|139.94|141.28|5,968 → 5,915|2,159 → 2,212|—|

计时合计从 58.055 秒变为 57.501 秒，按总输出除以总时间，吞吐变化 +0.96%。[整卡采样](../logs/qwen-service/final-paired-v31/gpu.csv)每 200 ms 一次，表中以各次运行结束前对应生成时长内 GPU 忙碌度至少 70% 的样本估算核心频率，显存频率中位数均为 11,001 MHz。部分新版运行时的核心频率更高，这个幅度不足以证明稳定加速。

每次前向只需一个投影分块，253 个矩阵合计的逻辑访问量由 15.153 TB 降至 14.728 TB（−2.80%）。逻辑访问计数不能换算为硬件总线的实际带宽利用率。

## 改动与实验依据

### 请求内预测表

[预测表](../aios-inference/src/forecast.rs)仍为每请求 128 项。原来低位相同的 token 会直接相互覆盖，现在最多探测 3 个相邻位置，检查完整 token ID。绕回、同键更新和全部占用时的替换都有测试。表仍随请求释放，核验模型和输出精度不变。

- [前 16 题筛选](../logs/qwen-service/probe-forecast31.log)中，实验编号 8 为原版，108 把已确认输入也加入表中，208 为三位置查找。实际推测窗口都为 8。前向次数依次为 717、731、708。另几种链长度、更新顺序和扩大查找范围的策略均未保留。
- [余下 112 题复验](../logs/qwen-service/hold-forecast31.log)前向 5,251 → 5,207，7,105 个输出 token 一致。全量统计包含初筛题目。128 题接受率由 2,159 / 38,157（5.66%）到 2,212 / 37,887（5.84%），增加 0.18 个百分点。分母包含首处纠正之后已投给模型的候选。
- [首次交替复测](../logs/qwen-service/paired-v31/pairs.csv)包含新预测表和压紧的权重布局，尚未加入下面的注意力改动。结果为 139.64 → 140.23 token/s。和本页开头的完整对照使用相同题目，两组数据不能相加。

### 显存权重布局

[CUDA 权重转换和投影](../aios-inference/src/host/resident.cu)把 Q4_K 中两行的四个 6 位系数合并为 24 位，以 16 位和 8 位两部分对齐存放。每 16 行、256 列由 2,368 降到 2,304 字节，和原始 GGUF 数据等大。Q6_K 布局、原始浮点乘数和运算精度保持不变。[GPU 测试](../aios-inference/src/host/verify_tensor.rs)用合成数据覆盖两个行位置各 4,096 种系数组合，另对照真实模型的 29,411,776 个投影值。

|字节数|v30|v31|
|---|---:|---:|
|253 个投影矩阵|2,538,963,840|2,489,934,720|
|含归一化参数的常驻权重|2,539,748,224|2,490,719,104|
|128 路配置的 KV 分配|3,308,617,728|3,356,983,296|

常驻权重少占 49,029,120 字节（46.76 MiB）。同一预算下 [Rust 运行时](../aios-inference/src/host/resident.rs)把其中 48,365,568 字节分给 KV，即 41 个四位置页，增加 164 个位置。128 路配置时总显存使用量只略有下降。KV 池的容量增长不代表可多开 164 路。

### 共享注意力读取

6 到 8 个输入位置、FP32 KV 的路径中，四个查询头共用同一组 K 和 V。计算 K 时保留 V 的物理偏移，沿用原本的同步点。循环按 8 项展开，保留因果顺序与 FP32 累加顺序。适用条件只取决于形状和运行时存储配置，CUDA Graph 重放时无需改变捕获参数。

[同进程轮换测试](../logs/qwen-service/attn-test31.log)对比逐头读取、原分组读取、保留偏移并分别展开 4、8、16 项五种实现。8 列共享页面、初始长度 64，5 轮的中位数分别为 15.272、14.234、13.353、13.173、13.331 微秒。日志中的负长度表示同一请求的推测行，绝对值是首行长度。[最终路径再测](../logs/qwen-service/attn-final31.log)在相同形状从 15.000 变为 13.203 微秒，初始长度 16 时从 8.133 变为 8.312 微秒。这里只计入注意力和输出打包。短上下文收益有限。

## 64 至 128 路

[v30](../logs/qwen-service/decode-final30.log) 和 [v31](../logs/qwen-service/decode-v31.log) 的三轮中位数，逐档预热一次。吞吐单位为 token/s，延迟单位为毫秒。每版各 1,104 份回答、69,840 个 token 匹配独立参考。另有单路 8 题连续执行三轮，v31 共核对 1,128 份回答、71,361 个 token。并发测试来自两次不同时间的完整运行，未对每档交替计时。

|路数|总吞吐|变化|新版每路|首字 P50|新版首字 P95|新版 TPOT P50|新版间隔 P95|
|---:|---:|---:|---:|---:|---:|---:|---:|
|64|2171.86 → 2232.95|+2.81%|34.89|220.98 → 217.77|267.84|24.97|27.44|
|80|2348.50 → 2376.45|+1.19%|29.71|256.80 → 257.74|299.36|29.45|32.12|
|96|2286.96 → 2379.59|+4.05%|24.79|335.22 → 326.91|376.33|35.14|37.83|
|128|2513.16 → 2487.37|-1.03%|19.43|420.71 → 423.38|423.43|45.16|48.49|

128 路的逻辑分块读取量从 196.44 GB 降至 192.56 GB。前向都是 71 次，该批没有推测候选。128 路吞吐比上轮略低，未证实高并发普遍提速。

## 控制台与验收差距

[调度器](../aios-inference/src/service.rs)之前用服务可配置的请求槽数量判断是否初始化预测表。主机控制台能调用同一组张量内核，但由于配置 8 个请求槽，跳过了初始化。为两种服务增加[同题检查](../aios-inference/src/host/audit.rs)后，[修复前的回归](../logs/qwen-service/gpu-tests-v31.log)在第 1 题发现相同的 64 个输出 token，控制台需要 48 次前向，宽服务只需 44 次。修复后，请求是否准备初始提示取决于推测开关与窗口大小。CPU 窄路径不会提交额外的 GPU 验证，入队时也会准备这张本地表。

- [固定普通问答](../logs/qwen-service/whole-v31-final.log)单路从 [v30](../logs/qwen-service/whole-v30.log) 的 49 次前向降到 44 次。三轮同题分别为 159.19、144.01、158.21 token/s，关闭推测中位数为 106.90。开启后中位数比 v30 的 144.01 高 9.86%。与 [llama.cpp 同机存档](../logs/qwen-service/whole/llama-trials-1.log)的 99.47 对比约为 1.59 倍，三轮输出一致。外部存档含本机 HTTP 开销，本引擎为进程内计时。
- 这道题要达到 198.94 token/s，生成 64 个 token 的总时间需从 404.52 ms 降至 321.71 ms 以内。按当前每次前向的平均成本，约需压到 35 次并再降低少量单次开销。另一种组合是保持 44 次，平均每次从约 9.19 ms 降到 7.31 ms。这是估算，实际还取决于首轮预填充与后续解码的时间分布。
- 8 路普通问答首轮复测中位数为 612.14 token/s，低于上轮 778.23。关闭推测也只有 618.06。两者输出完全一致，与外部存档匹配 18/24。数值审计定位到第 2 题第 24 个 token 和第 6 题第 62 个 token 的分歧，参考 token 均为次选。
- [规律数字任务](../logs/qwen-service/score-v31-final.md)单路 659.66、8 路 2,026.77 token/s，约为各自存档的 6.95 和 3.28 倍。规律序列结果不能推广到普通对话。旧的 vLLM 和 SGLang 换算使用不同模型精度、硬件和上下文，无法作为同负载验收依据。
- 维持原要求。普通单路 2 倍、整体 4 倍、内存或显存及可用带宽利用率 90% 尚未验收。本轮没有运行第三方推理引擎，没有变更模型、KV 精度或 VMware 镜像。

## 交付版本复验

[最终 GPU 回归](../logs/qwen-service/gpu-tests-v31-final.log) 19 项全部通过，包括 4 个中英文问题在控制台与宽服务之间的输出、前向次数和预测计数一致性。真实模型投影的最坏相对 L2 误差为 0.00000017。

同一日志中，预热后 3 轮中位数的纯读取为 322.95 GB/s。1 列投影按逻辑权重大小计为 297.95 GB/s，8 列投影为 249.74 GB/s，分别相当于纯读探针的 92.26% 和 77.33%。单路推测通常会使用 8 列。这些是同机微基准的比值，无法证明物理带宽达到 90%。

- [单路全量复跑](../logs/qwen-service/window-delivery31.log)在最终二进制文件上确认了 128 道题、8,124 个输出、5,915 次前向和 2,212 个接受候选，逐 token 相同。该次累计吞吐 135.11 token/s，低于交替测试的 141.28，体现了计时波动。
- [单独重测 128 路](../logs/qwen-service/decode-delivery31.log)三轮中位数 2,540.66 token/s，每路 19.85，首字 P50 为 411.32 ms，384 份输出全部匹配。与完整扫测时的 2,487.37 相比差约 2.1%，两次都保留。
- 8 路复核使用同一组 8 道题，通过宽服务交替跑 [旧](../logs/qwen-service/decode-abba-1-control-v31.log)、[新](../logs/qwen-service/decode-abba-2-candidate-v31.log)、[新](../logs/qwen-service/decode-abba-3-candidate-v31.log)、[旧](../logs/qwen-service/decode-abba-4-control-v31.log)。每组预热 1 轮、正式 3 轮，每版 48 份输出共 3,042 个 token 均与本引擎独立贪心参考一致。按总量除以总耗时得到 741.10 → 773.72 token/s，逐轮中位数为 728.41 → 787.67。没有复现控制台基准中的大幅退步。[GPU 采样](../logs/qwen-service/abba-8-v31.csv)显示四组核心频率中位数依次为 2,092、1,931、1,800、1,432 MHz，最后一组显存频率也从 12,001 降到 11,001 MHz。测试入口和频率存在差异，不能断言已排除所有回退，或已获得稳定加速。

## 复现

脚本 [Compare-AiosDecode.ps1](../tools/Compare-AiosDecode.ps1) 增加了可选的 `-SweepSize`，可以在一次装载中顺序跑一组问题。范围超出 128 条参考时，脚本会在创建目录和启动进程前报错。默认仍按原有每组 8 道题的方式运行。以下命令使用已有的 Windows GNU Rust 工具链、本地模型与校验记录。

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
$old = "$log/control-v30.exe"
& ../tools/Compare-AiosDecode.ps1 -Model $model -Reference $ids -Control $old -Candidate $scale -SweepSize 32 -Offsets @(0,32,64,96) -OutDir "$log/verify-$(Get-Date -Format yyyyMMdd-HHmmss)"
& $scale $model --decode $ids 1,64,80,96,128 3 fp32
foreach ($bin in @($old,$scale,$scale,$old)) {
    & $bin $model --decode $ids 8 3 fp32
    if ($LASTEXITCODE) { throw '8-way comparison failed' }
}
& ./target/release/examples/ablation.exe $model "$log/whole"
cargo test --offline --no-default-features
cargo test --offline --features host --all-targets
cargo test --offline --release --features host --lib host::gpu:: -- --ignored --nocapture --test-threads=1
```

## 交付记录

[无标准库测试](../logs/qwen-service/no-std-v31-final.log) 28 项、[主机测试](../logs/qwen-service/host-all-v31-final.log) 41 项、[桌面共享代码测试](../logs/qwen-service/desktop-shared-v31-final.log) 30 项通过。[离线包](../logs/qwen-service/package-v31-final.log)完成编译验证，37 个源码、示例和说明文件的哈希与工作区一致。未包含模型、未向外部发布。仍有 Cargo 发布元数据、桌面测试未使用方法和功能条件相关的警告。

[对照程序和参考文件的散列](../logs/qwen-service/final-paired-v31/hashes.csv)对应统一控制台前的并发构建，之后的调整仅取消了 8 槽控制台的初始化限制。此前宽服务的请求槽常量为 128，始终会初始化。源码包包含最终统一版本。

|交付物|SHA-256|
|---|---|
|最终 scale.exe|`25918640DCF2BDF616C13EB7547155360FF849A532CDE7A56E18BD388F6D9E3E`|
|resident.ptx|`1573873B93E19AD7E7AF8F9845D84F3A625F48FB1F95EEB426A528A6676BA425`|
|离线源码包|`537BAC05FB813C7C7B441AC1267334F96645E0225E696CE9A9F37A00326A13DC`|
