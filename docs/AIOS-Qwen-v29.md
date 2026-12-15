# AIOS v29 · Q4_K_M 输出层融合与跨分块权重复用

2026-12-14 · Windows 主机 · RTX 5070 Laptop · 固定 Qwen3-4B-Instruct-2507 Q4_K_M · FP32 KV

[自研引擎](../aios-inference/README.md) · [GPU 内核](../aios-inference/src/host/resident.cu) · [调度](../aios-inference/src/host/resident.rs) · [单路草稿](../aios-inference/src/forecast.rs) · [源码包](../logs/qwen-service/aios-inference-v29.crate)

## 输出层

- 将选中行的归一化、13 位幅度舍入和分组量化合并，直接写入张量核的输入布局。保留原来的运算顺序，补齐的列显式清零。
- 宽度 1–8 也走分块选词。每个预测位置从写入 151,648 个浮点分数变成写入 9,478 个分数与词号对，单次写入从 606,592 降到 75,824 字节，少 87.5%。并列时取较小的有效词号。最终归约由每个位置 128 个分块减到 32 个，覆盖包括最后一个不完整分块在内的全词表。
- 计入临时向量、分数和归约缓冲区的一次写回及读回，8 个预测位置合计少 8.27 MiB，128 个位置少 2.69 MiB。宽批次在 v28 已有分块选词。这里计算的是逻辑数据量，未测量实际 DRAM 事务。数值审计只在首个分歧处重建全词表。
- [校验用例](../aios-inference/src/host/verify_tensor.rs)对照了 245,760 个归一化值、不同宽度下含填充的打包字节、不同批次的完整投影与分块选词。写入前先用非零值填满目标区，防止旧的零值掩盖漏写。

## 预填充

[隔离内核实验](../logs/qwen-service/probe-192-clean-v29.log)在相同运行时轮换四种策略。第 0 轮预热，下面是余下四轮每次扫过对应权重的平均耗时，单位 ms。权重扫读不包含输出头。

|权重|两块 96 列|单块 192 列|限制寄存器的单块 192 列|相邻两块 96 列|
|---|---:|---:|---:|---:|
|Q4_K|39.46|42.21|44.75|36.97|
|Q6_K|5.96|10.00|10.64|5.66|

单块 192 列方案已撤回。129–160 个输入位置使用相邻的两个 80 列分块，161–192 个位置使用相邻的两个 96 列分块，让使用相同权重行的线程块在网格中相邻，增加缓存复用机会。逻辑权重读取仍是两遍，缓存命中率未直接测得。首版在通用内核加入判断后 80 路吞吐下降，最终使用独立特化，解码内核保留原索引。

## 并发回归

[旧版](../logs/qwen-service/decode-control-29.log)、[通用分支试验](../logs/qwen-service/decode-v29.log)、[最终特化](../logs/qwen-service/decode-final-29.log)均按 128、96、80、64 路运行。每档一次预热，三轮统计中位数，吞吐单位 token/s，延迟单位 ms。每个版本各有 1,104 份输出、69,840 个 token 与相同独立贪心参考完全一致。

|路数|v28|通用分支|v29|相对 v28|每路|首字 P50|TPOT P50|间隔 P95|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|64|2074.09|2076.15|2089.09|0.72%|32.64|278.44 → 288.11|25.98|28.07|
|80|2245.07|2052.69|2254.51|0.42%|28.18|330.80 → 337.46|29.94|32.70|
|96|2231.57|2195.60|2235.82|0.19%|23.29|441.54 → 456.48|36.35|40.15|
|128|2387.77|2373.39|2256.46|-5.50%|17.63|535.14 → 573.77|47.67|51.49|

128 路另做顺序为 [旧](../logs/qwen-service/decode-abba-1-control-v29.log) → [新](../logs/qwen-service/decode-abba-2-candidate-v29.log) → [新](../logs/qwen-service/decode-abba-3-candidate-v29.log) → [旧](../logs/qwen-service/decode-abba-4-control-v29.log) 的交替复验。每次重新加载模型，预热 1 次、正式 2 轮。各版各 512 份输出、32,496 个 token 完全匹配。[GPU 采样](../logs/qwen-service/abba-128-v29.csv)覆盖四次运行。吞吐中位数 2,392.14 → 2,375.75 token/s（−0.68%），按总 token 除以总用时为 2,394.53 → 2,361.67。每轮首字 P50 的中位数 537.28 → 551.48 ms。高并发和首字提速仍未达标。

## 冷启动推测

[窗口宽度试验](../logs/qwen-service/window-dev29.log)的 16 道题中，宽度从 8 缩到 2 时，接受比例由 6.61% 升到 12.72%，但前向从 718 次增加到 905 次。因此保留默认宽度 8。

[候选试验](../logs/qwen-service/window-variants29.log)在第 16–27 题比较多种末列补齐方法。试验编号 8 为原策略，1208 为最终候选。单活跃请求还有至少三个猜测位置，并且上次预测不能覆盖整段时，仅把最后一列改为上一列的暂定值。其他位置以及多路调度不变。所有草稿仍由当前模型逐个核验。

|问题范围，从 0 起|原前向次数|新前向次数|原接受数 / 候选数|新接受数 / 候选数|
|---|---:|---:|---:|---:|
|开发 16–27|561|550|207 / 3,584|218 / 3,493|
|[复验 40–87](../logs/qwen-service/window-hold29.log)|2,300|2,287|749 / 14,732|762 / 14,650|
|[复验 88–127](../logs/qwen-service/window-confirm29.log)|1,880|1,883|680 / 12,065|677 / 12,073|

两组复验合计 88 题，前向减少 10 次，4,180 → 4,170。接受率从 5.33% 到 5.38%。部分题组退步，收益有限。这里的接受率涵盖所有候选，分母不包含已提交的真实输入。

**去重合计 128 题**　两个版本的 8,124 个输出 token 全部匹配。前向从 5,990 次降至 5,968 次，减少 22 次（0.37%）。草稿接受从 2,137/38,315（5.58%）提高到 2,159/38,157（5.66%），增加 0.08 个百分点。此汇总包含筛选候选时的题目，不能当作独立泛化验证。下面列出拼接规则。不同阶段的硬件状态和内核有变化，仅合计输出和计数，不汇总这些阶段的耗时。

- 第 0–31 题取旧策略 [0–15](../logs/qwen-service/window-dev29.log) 的窗口 8、[16–23](../logs/qwen-service/decode-v28-check29-16.log)、[24–31](../logs/qwen-service/decode-v28-check29-24.log)，新策略取[最终构建 0–31](../logs/qwen-service/window-complete29.log)。
- 第 32–39 题使用下方交替对照偏移 32 的一对结果。第 40–127 题使用上表两组复验，编号 8 与 1208 分别使用对应补齐规则，实际窗口都是 8，试验编号未保留在服务代码中。

[交替对照 32 题](../logs/qwen-service/paired-v29/pairs.csv)按偏移 8、32、56、112 各测 8 题，两个版本都逐 token 匹配 2,009 个输出。按总量除以总用时，v28 为 136.90、v29 为 137.36 token/s，前向从 1,452 增至 1,458，接受率 6.05% → 5.96%。题集与上述复验有交集，不能直接加总。[频率采样](../logs/qwen-service/paired-v29/gpu.csv)有波动。

## 原验收目标

- [固定普通问答](../logs/qwen-service/whole-v29.log)单路推测关 107.34、开 143.72 token/s，首字 P50 为 9.72 ms。[同机 llama.cpp 存档](../logs/qwen-service/whole/llama-trials-1.log)为 99.47，三次同题逐 token 一致，约 1.44 倍。2 倍门槛为 198.94 token/s，仍差 55.22。8 路推测关 775.09、开 762.40，与外部参考只匹配 18/24，不能作为等输出胜出证据。
- [规律数字任务](../logs/qwen-service/score-v29.md)单路 609.56，8 路 2,047.28 token/s，分别为各自存档的 6.43 和 3.31 倍。数字序列的高推测接受率不适用于普通问答。存档带本机 HTTP 开销，AIOS 是进程内计时。本轮只启动自研引擎。vLLM、SGLang 保留既有估算口径，没有同机胜出证据。
- 继续保持普通单路 2 倍、整体 4 倍、内存或显存和可用带宽利用率 90% 的验收目标。未改模型、KV 精度或来宾镜像。

## 复现

```powershell
Set-Location 'D:/ai/aios/aios-inference'
$env:RUSTFLAGS = '-C target-feature=+avx2'
$model = (Resolve-Path '../models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf').Path
$log = '../logs/qwen-service'
$env:AIOS_QWEN_FILE = $model
$env:AIOS_AUDIT = (Resolve-Path $log).Path
cargo build --offline --release --features host --examples
$scale = './target/release/examples/scale.exe'
& $scale $model --decode "$log/isolated-v24.ids" 128,96,80,64 3 fp32
& $scale $model --decode "$log/isolated-v24.ids" sweep-8,6,4,2 16 0
& ../tools/Compare-AiosDecode.ps1 -Model $model -Reference "$log/isolated-v24.ids" -Control "$log/control-v28.exe" -Candidate $scale -Offsets @(8,32,56,112) -OutDir "$log/recheck-$(Get-Date -Format yyyyMMdd-HHmmss)"
cargo test --offline --release --features host --lib host::gpu:: -- --ignored --nocapture --test-threads=1
```

[无标准库](../logs/qwen-service/no-std-v29.log) 26 项、[主机](../logs/qwen-service/host-all-v29.log) 39 项、[桌面共享代码](../logs/qwen-service/desktop-shared-v29.log) 28 项通过。[首轮 GPU](../logs/qwen-service/gpu-tests-v29.log) 15 项通过。分离预填充内核后[重跑 10 项 GPU 测试全部通过](../logs/qwen-service/gpu-v29-final.log)，包含 129、160、161 和 192 列边界，29,411,776 个投影值的最坏相对 L2 误差为 0.00000017。[离线包](../logs/qwen-service/package-v29.log)已核对 37 个文件，未包含模型，未发布。

SHA-256 为 `73AE505FA3DB0A196FAC8E579200B1628A0CE00B3EC9BE70A19AE4DB619223AB`。
