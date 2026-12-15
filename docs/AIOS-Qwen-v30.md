# AIOS v30 · 固定对话模板复用与高并发首字延迟

2026-12-14 · Windows 主机 · RTX 5070 Laptop 8 GB · Qwen3-4B-Instruct-2507 Q4_K_M · 默认 FP32 KV

[调度器](../aios-inference/src/service.rs) · [GPU 页表与内存布局](../aios-inference/src/host/resident.rs) · [回归测试](../aios-inference/src/host/audit.rs) · [离线源码包](../logs/qwen-service/aios-inference-v30.crate)

## 128 路交替对照

每次单独启动一个本地 Rust 程序，加载同一文件，预热 1 轮，正式 2 轮。顺序为 [v29](../logs/qwen-service/decode-abba-1-control-v30.log) → [v30](../logs/qwen-service/decode-abba-2-candidate-v30.log) → [v30](../logs/qwen-service/decode-abba-3-candidate-v30.log) → [v29](../logs/qwen-service/decode-abba-4-control-v30.log)。每轮新建服务、128 个不同工作区、最多生成 64 token。计时含请求提交、模板计算、预填充和解码，不含模型装载。每版共 512 份回答，32,496 个输出 token 与[独立贪心结果](../logs/qwen-service/isolated-v24.ids)逐个一致。绝对时延单位为毫秒，分位数按每轮先计算再取四轮中位数。

|指标|v29|v30|变化|
|---|---:|---:|---:|
|总吞吐中位数，token/s|2,365.28|2,494.48|+5.46%|
|总 token 数除以总时间，token/s|2,351.39|2,479.02|+5.43%|
|每路平均吞吐，token/s|18.48|19.49|+5.46%|
|首字 P50|556.15|432.49|−22.24%|
|首字 P95|616.62|432.54|−29.85%|
|每请求首字后平均间隔 P50|45.49|44.85|−1.41%|
|逐 token 间隔 P95|49.13|48.77|−0.73%|

[整卡采样](../logs/qwen-service/abba-128-v30.csv)每 200 毫秒一次。四组计算窗口的核心频率中位数依次为 1,710、1,725、1,800、1,717 MHz，显存频率均为 9,001 MHz。硬件频率波动会影响计时，尤其是很小的解码间隔差异。采样峰值 5,948 / 8,151 MiB（72.97%），含整卡其他分配。显存占用、GPU 忙碌时间和显存带宽是三项不同指标。没有实测证据表明带宽利用率达到 90%。

## 计算量为何减少

- 每轮 1,894 个逻辑输入位置，保留首次计算的 3 个固定协议 token，跳过 381 个重复位置（20.12%）。用户输入从第四个位置开始，保持独立的工作区认证、页配额与前缀查找。当前并发测试的用户前缀和历史命中均为零。
- [仅复用模板](../logs/qwen-service/decode-v30.log)后，128 路前向由 74 次减少到 72 次。调度器给每条活跃请求至少一个位置，计入提前结束预填充的请求在后续各轮需要的解码位置。若平均分配会超出剩余预算，则先缩短最长的输入尾部。[加入调度优化](../logs/qwen-service/decode-leveled30.log)后降至 71 次，每轮实际处理 9,512 行。
- 128 路按分块累计的逻辑投影读取量从 210.72 GB 降到 196.44 GB（−6.78%）。这一计数包含跨块重复引用，实际显存传输还受缓存影响。
- 把互不重叠的计算阶段共用的临时区从 16 MiB 压到 15 MiB。固定模板的 KV 放在每层私有页池后方，FP32 共用 864 KiB，私有页预算不变。服务重建后重新计算模板，不持久化用户数据。交替对照完成后，同一条路径也用于单请求起步的服务及控制台，以下用最终构建复测。

## 最终构建的并发复测

[交互图表和逐轮明细](AIOS-Qwen-v30.html) · [v29 对照](../logs/qwen-service/decode-control30.log) · [v30 最终构建](../logs/qwen-service/decode-final30.log)

每版每档预热 1 轮，正式 3 轮。各有 1,104 份计时回答、69,840 个输出 token 与独立参考完全一致。每档均达到标示的同时解码数。下表取三轮中位数。两版的并发测试顺序相反，128 路的交替对照单独列于上方。

|并发|每轮前向|跳过的模板位置|总吞吐 token/s|变化|新版每路 token/s|首字 P50 ms|首字 P95 ms|TPOT P50 ms|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|64|69 → 68|189|2170.72 → 2171.86|+0.05%|33.94|273.66 → 220.98|316.72 → 273.92|24.82 → 25.78|
|80|70 → 69|237|2251.66 → 2348.50|+4.30%|29.36|313.61 → 256.80|368.40 → 297.25|30.28 → 29.87|
|96|71 → 70|285|2279.39 → 2286.96|+0.33%|23.82|429.67 → 335.22|429.73 → 385.88|35.02 → 36.77|
|128|74 → 71|381|2356.33 → 2513.16|+6.66%|19.63|563.23 → 420.71|624.78 → 420.75|45.50 → 44.63|

64、96 路的吞吐改善不到 1%，首字后的平均间隔有所增加。128 路吞吐增长主要来自缩短预填充。首字 P50 和 P95 接近，表示大部分请求集中在同一轮拿到首字。单路推测不能解释这个结果，128 路这一批的推测候选数为零。

## 单路推测实验

测试时固定 8 列，在请求内部的后继预测和之前保留的预测不一致时，尝试用最后一列并行验证一个备选首 token。命中后才在设备内搬回该行 KV。两种改法均已从交付源码撤回。

|实验|题数|原前向|实验前向|备选命中 / 尝试|输出一致|
|---|---:|---:|---:|---:|---:|
|[末列替换](../logs/qwen-service/window-alt30.log)|128|5,968|6,001|82 / 2,138|8,124 / 8,124|
|[补齐主链并保留后续提示](../logs/qwen-service/window-altb30.log)|32|1,455|1,476|22 / 553|2,043 / 2,043|

第二行使用[同一组第 0–31 题](../logs/qwen-service/window-complete29.log)，不能与第一行累加。备选能增加部分首位命中，但会挤占原链后段。第一版总接受数从 2,159 降到 2,126，未减少净计算量。

[原版全量复跑](../logs/qwen-service/window-control30.log)与[最终构建全量复跑](../logs/qwen-service/window-final30.log)均为 128 题，逐题重建服务。两版各 8,124 个输出 token 全部匹配，均为 5,968 次前向，接受 2,159 / 38,157（5.66%）。累计吞吐 133.63 → 137.48 token/s，来自各一次连续运行。推测效率没有变化，不能据此证明单路稳定提速。

## 原目标与外部参照

- [固定普通问答](../logs/qwen-service/whole-v30.log)单路关闭推测 108.36、开启 144.01 token/s，首字 P50 为 9.81 ms。与[同机 llama.cpp 存档](../logs/qwen-service/whole/llama-trials-1.log)单路 99.47 相比约 1.45 倍，距 198.94 还差 54.93 token/s。同一道题重复三轮，输出都一致。存档含本机 HTTP 开销，AIOS 使用进程内计时。
- 普通 8 路的 136 个输入位置实际计算 115 个，首字 P50 从 [v29](../logs/qwen-service/whole-v29.log) 的 43.40 ms 降到 33.21 ms。打开推测 778.23 token/s，关闭 789.44。开关之间逐 token 一致，但与外部参考只一致 18/24。数值审计中第 2 题第 24 个 token 和第 6 题第 62 个 token 首次出现分歧，参考 token 均为本引擎次选。
- [规律数字题与旧估算](../logs/qwen-service/score-v30.md)单路 614.96、8 路 2,019.31 token/s，各自为存档的 6.48 和 3.27 倍。规则序列不能代表普通问答。vLLM、SGLang 旧折算的 536.30、536.90 token/s 来自更长上下文和不同硬件，不能用于宣称同条件超越。
- 普通单路 2 倍、整体 4 倍、内存或显存及可用带宽利用率 90% 均保持原要求，尚未验收。只运行本项目引擎，没有启动其他推理服务或修改 VMware 镜像。

## 复现方法

在已配置本项目 Rust GNU 工具链的 PowerShell 中执行。基准采用同一份已固定散列的 GGUF，结果文件只在生成结束后用于逐 token 校验。

```powershell
Set-Location 'D:/ai/aios/aios-inference'
$env:RUSTFLAGS = '-C target-feature=+avx2'
$model = (Resolve-Path '../models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf').Path
$log = (Resolve-Path '../logs/qwen-service').Path
$env:AIOS_QWEN_FILE = $model
$env:AIOS_AUDIT = $log
cargo build --offline --release --features host --examples
$scale = './target/release/examples/scale.exe'
$old = "$log/control-v29.exe"
$ids = "$log/isolated-v24.ids"
foreach ($bin in @($old,$scale,$scale,$old)) {
    & $bin $model --decode $ids 128 2 fp32
    if ($LASTEXITCODE) { throw '128-way comparison failed' }
}
& $scale $model --decode $ids 64,80,96,128 3 fp32
& $scale $model --decode $ids sweep-8 128 0
& ./target/release/examples/ablation.exe $model "$log/whole"
cargo test --offline --no-default-features
cargo test --offline --features host --all-targets
cargo test --offline --release --features host --lib host::gpu:: -- --ignored --nocapture --test-threads=1
```

## 回归与交付

[无标准库测试](../logs/qwen-service/no-std-v30.log) 27 项、[主机测试](../logs/qwen-service/host-all-v30.log) 40 项、[桌面共享代码测试](../logs/qwen-service/desktop-shared-v30.log) 29 项通过。[单独运行的真实 GPU 测试](../logs/qwen-service/gpu-tests-v30.log) 17 项通过，覆盖请求取消、工作区隔离、补位、服务空闲后复用、图重放和投影对照。29,411,776 个投影值与独立实现的最坏相对 L2 误差为 0.00000017。该指标只对应被检验的投影，不能保证所有回答都与外部引擎一致。

[离线包编译验证](../logs/qwen-service/package-v30.log)通过，逐个比对了 37 个源文件、示例和说明文件。未打包模型或发布到外部。Cargo 报告缺少公开发布所需的部分元数据，桌面测试仍有未使用方法和功能条件相关的编译警告。

|文件|SHA-256|
|---|---|
|v29 对照程序|`4AAC47A95443333B90CDFC973EB8FA22453C6293C08F0DFF98436A8A2FD6BD9E`|
|最终 scale.exe|`3393277EBF6546AFF7893B8A0E7BE8861D69707D05CF9C5F7CEF1B4642ECA891`|
|独立贪心参考|`430D2B23973CC243330ACB7A143B367AF7F9DA88B35DE6ED2B3B64945B9F2404`|
|v30 源码包|`C4074AF09DDB3601F20B0D905D6B71C694B12D61A12DD99D9F4378D66C290BDC`|
