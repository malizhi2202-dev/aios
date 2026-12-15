# AIOS v28 · 混合精度与实测结果

2026-12-14 · Windows 主机 · RTX 5070 Laptop 8151 MiB · Qwen3-4B-Instruct-2507 Q4_K_M

[交互试算和启动命令](AIOS-Qwen-v28.html) · [运行说明](../aios-inference/README.md) · [Rust 精度配置](../aios-inference/src/precision.rs) · [CUDA 内核](../aios-inference/src/host/resident.cu) · [离线源码包](../logs/qwen-service/aios-inference-v28.crate)

## 怎么选

日常使用保留默认配置。遇到 KV 容量限制先试 FP16，再评估 INT8。FP4 和 INT4 的缓存占用最低，但这组固定问题下回答变化很大。所有覆盖模式都需重新创建运行时。主机只启动了 AIOS 自研引擎。AIOS 来宾和 VMware 镜像没有改动。

```powershell
Set-Location 'D:/ai/aios/aios-inference'
$model = (Resolve-Path '../models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf').Path
& ./target/release/examples/ask.exe $model tensor 'fp16/int8+fp8/fp8@0..2'
```

上面的 K 用 FP16，V 用 INT8。第 0 和第 1 层的 Q、K、V、O、gate、up、down 投影均用 FP8 权重和激活。[实机中文对话](../logs/qwen-service/ask-v28.log)记录了 2,636,802,944 字节权重、112.5 MiB KV 和 E4M3 MMA。省略层范围会覆盖全部 36 个块。词嵌入和输出头保留 Q6_K，归一化参数、残差和注意力累加保留 FP32。底层仍只加载固定哈希的 Q4_K_M 模型，转成高精度无法恢复量化前的信息。

## 数据类型与计算路径

- 默认权重保留 Q4_K 与 Q6_K 分块。主投影用 INT8 操作数，组内 INT32 点积，FP32 缩放和累加。FP32 KV 仅表示 K、V 的存储格式。
- FP16/FP16 与 BF16/BF16 直接用对应矩阵指令。FP8/FP8 使用独立的 [E4M3 内核](../aios-inference/src/host/fp8.ptx)，设备能力达 8.9 时按需加载，较早的受支持设备走解码后 FP32 路径。本机实际执行了原生 FP8。[NVIDIA PTX 规范](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)
- INT8、INT4、FP4 相互组合走 INT8 MMA。E2M1 的绝对值为 0、0.5、1、1.5、2、3、4、6，乘 2 可精确映射到整数，组系数除 2。其余组合使用 FP32 乘加。FP4 属内部压缩格式，未实现原生 FP4 MMA 或 NVFP4 文件导入。
- 每 32 个低位值附一个 FP32 缩放系数。归一化、注意力和门控直接写入目标激活布局。默认临时区 22 MiB，投影覆盖时 27 MiB。预算不足会在上传权重前拒绝。[全层 FP16 实测](../logs/qwen-service/oversized-v28.log)需要 7,585,876,864 字节权重，超过当时可分配的 5,599 MiB。
- 各精度可独立用于 K、V、W、A。[GPU 测试](../logs/qwen-service/gpu-tests-v28-final.log)验证了 49 组 W/A 的 7,056 个结果，最大绝对误差 0.00000191，及 49 组 K/V 的 602,112 个注意力值，最大绝对误差为 0。后者将 CPU 按目标格式舍入的缓存交给 FP32 注意力对照。两组测试独立，未逐一生成所有 2,401 种四元组合的完整回答。

## KV 体积与输出变化

同一批 128 道中英文问题，与 [默认独立贪心输出](../logs/qwen-service/isolated-v24.ids) 比较。完全一致要求每个 token 和长度都相同。共同前缀为每题首次分歧前相同 token 数之和。两者都不代表语义正确率。

|K / V|每 token，KiB|完全一致|共同前缀 / 8,124|
|---|---:|---:|---:|
|[FP32](../logs/qwen-service/decode-v28.log)|288|128/128|8124|
|[FP16](../logs/qwen-service/isolated-v25-half.ids)|144|72/128|6230|
|[BF16](../logs/qwen-service/decode-v28-bf16.log)|144|77/128|6412|
|[INT8](../logs/qwen-service/isolated-v28-int8.ids)|81|62/128|5760|
|[FP8](../logs/qwen-service/decode-v28-fp8.log)|81|44/128|5362|
|[INT4](../logs/qwen-service/decode-v28-int4.log)|45|0/128|1341|
|[FP4](../logs/qwen-service/decode-v28-fp4.log)|45|0/128|1565|
|[FP16 / INT8](../logs/qwen-service/decode-v28-fp16-int8.log)|112.5|69/128|6339|
|[FP8 / INT4](../logs/qwen-service/decode-v28-fp8-int4.log)|63|12/128|3344|

[独立工作区长请求](../logs/qwen-service/shared-v28.log)每路 33 个输入位置，最多生成 64 个 token。同一显存预算下 FP32 接纳 112 路，FP16 和 INT8 都接纳 128 路。允许同工作区复用前缀时三种格式均接纳 128 路，各自匹配同格式的独立结果。物理池可按预算改变页数，每个 token 的节省比例不能直接换算为整卡节省比例。

## 生成速度

[默认精度](../logs/qwen-service/decode-v28.log)各档预热一次，正式三轮取中位数，隔离工作区。单位为 token/s 和毫秒。每路速度为总吞吐除以路数。时间包含预填充。

|并发|总吞吐|每路|首字 P50|TPOT P50|间隔 P95|逐 token 一致|
|---:|---:|---:|---:|---:|---:|---:|
|64|2128.58|33.259|266.441|25.589|27.808|192/192|
|80|2148.07|26.851|331.924|31.52|34.401|240/240|
|96|2190.5|22.818|447.904|36.436|40.789|288/288|
|128|2266.13|17.704|569.823|47.585|51.247|384/384|

同场景 128 路 [FP16](../logs/qwen-service/decode-v28-half-fast.log) 2350.20、[INT8](../logs/qwen-service/decode-v28-int8-fast.log) 2341.70 token/s，三轮分别与自身精度下的独立输出一致。不同精度的输出长度不同，以上仅供评估。

[交替复测](../logs/qwen-service/paired-v28/pairs.csv)将本轮默认路径与 v27 程序交替执行，64 份单路回答共 4,066 个 token 逐一匹配。按总 token 除以总时长，v27 为 128.33，本轮为 137.09 token/s。两侧都是 2,932 次前向，推测接受 1,140/18,803（6.06%）。[GPU 频率](../logs/qwen-service/paired-v28/gpu.csv)有差异，未证明默认路径稳定提速。冷启动推测命中率没有改善。

## 8 路同题切换投影精度

每组同一批 8 题，预热一次，3 轮中位数。每组精度都会重新打开引擎。严格对照只认逐 token 匹配的输出。各行的一致数按 8 道唯一题计。

|缓存 K / V|投影覆盖|权重 GB，十进制|吞吐 token/s|匹配默认输出|
|---|---|---:|---:|---:|
|[FP32 / FP32](../logs/qwen-service/compare8-v28-fp32.log)|无|2.540|752.72|8/8|
|[FP16 / INT8](../logs/qwen-service/compare8-v28-fp16-int8-drift.log)|无|2.540|676.89|6/8|
|[FP16 / INT8](../logs/qwen-service/compare8-v28-fp16-int8+fp8-fp8@0..2-drift.log)|前两层 FP8 / FP8|2.637|662.68|6/8|
|[FP16 / INT8](../logs/qwen-service/compare8-v28-fp16-int8+fp8-fp8-drift.log)|36 层 FP8 / FP8|4.407|396.95|1/8|

FP8 扩大了原 Q4_K_M 权重的物理体积。当前覆盖路径的权重每次跨 8 列复用，默认路径最多跨 128 列复用。低位存储与矩阵指令支持并不保证端到端提速。[全层 FP8 开关推测](../logs/qwen-service/fp8-parity-v28.log)在自身精度下结果一致，和 llama.cpp 存档仍有差异。

## 外部参照与验收

[本机 llama.cpp 加载记录](../logs/qwen-service/whole/llama-cuda-1.log)显示 216 个 Q4_K、37 个 Q6_K 与 145 个 F32 张量，K、V 均为 FP16。[llama.cpp 参数](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)允许分别选择缓存类型。[vLLM 参数](https://docs.vllm.ai/en/latest/configuration/engine_args/)与 [SGLang 参数](https://docs.sglang.io/docs/advanced_features/server_arguments)均区分模型精度、量化方案和 KV 格式。FP16、BF16、FP8、INT8、INT4、FP4 等方案取决于硬件、检查点和后端，[vLLM 量化矩阵](https://docs.vllm.ai/en/latest/features/quantization/)列出了兼容范围。未启动任何外部引擎。

- [普通问答](../logs/qwen-service/whole-v28.log)单路中位数 141.84 token/s，首字 P50 为 9.98 ms，相对 [llama.cpp 存档](../logs/qwen-service/whole/llama-trials-1.log) 99.47 为 1.43 倍，三次同题逐 token 一致。8 路 741.92 token/s，首字 P50 为 42.69 ms，与 [8 路存档](../logs/qwen-service/whole/llama-trials-8.log)仅 18/24 一致。
- [双方 FP16 KV](../logs/qwen-service/final-half-v28.log)单路 143.34 token/s，3/3 一致，约 1.44 倍。8 路 734.13 token/s，21/24 一致。[数字任务](../logs/qwen-service/final-half-numeric-v28.log)在 8 路触发逐 token 校验失败，该分数无效。
- [默认精度规则数字题](../logs/qwen-service/score-v28.md)单路 586.37 token/s，8 路 1833.73 token/s，分别约为归档的 6.18 倍和 2.97 倍。规则题的推测接受率不能代替开放问答，归档含本地 HTTP，AIOS 用进程内计时。vLLM、SGLang 仍仅作历史折算参照。普通问答 2 倍、整体 4 倍、内存或显存利用率和带宽利用率 90% 均未通过验收。

## 复现与核对

在引擎目录设置上文的 `$model` 后执行。默认严格检查输出，`-drift` 只用于记录不同精度的分歧。下列命令不启动其他推理引擎。

```powershell
$log = '../logs/qwen-service'
$env:RUSTFLAGS = '-C target-feature=+avx2'
$env:AIOS_QWEN_FILE = $model
$env:AIOS_AUDIT = (Resolve-Path $log).Path
cargo build --offline --release --features host --examples
cargo test --offline --release --features host --lib host::gpu:: -- --ignored --nocapture --test-threads=1
$scale = './target/release/examples/scale.exe'
& $scale $model --decode "$log/isolated-v24.ids" 1,64,80,96,128 3 fp32
& $scale $model --decode "$log/isolated-v28-int8.ids" 1,128 3 int8
& $scale $model --decode "$log/isolated-v24.ids" 8 3 'fp16/int8+fp8/fp8-drift'
& ./target/release/examples/ablation.exe $model "$log/whole" 8 fp16
```

[无标准库](../logs/qwen-service/no-std-v28.log) 25 项、[主机](../logs/qwen-service/host-all-v28.log) 38 项、[桌面共享代码](../logs/qwen-service/desktop-shared-v28.log) 27 项、[GPU](../logs/qwen-service/gpu-tests-v28-final.log) 15 项通过。另行执行的 FP16 数字对照因输出不同未通过。[离线包](../logs/qwen-service/package-v28.log)已核对源码、示例和说明共 37 个文件。未发布，模型不包含在包内。包 SHA-256 为 `3F38354D9F3F7DA9A74AF5C63D84AC4325287393FA0EBEF35FDA371923F73DB2`。
