# Windows 单设备推理复测 · 2026-12-16

基于 `d05af3d` 和本轮 [Packed 修改](../aios-inference/src/host/resident.rs#L682)。Windows 原生 Ryzen 9 8945HX 和 RTX 5070 Laptop，Qwen3-4B-Instruct-2507 Q4_K_M。三组使用同一个 release 版 [report.exe](../aios-inference/examples/report.rs)，按 Packed、Tensor、CPU 的次序串行运行。每组完成后进程退出，两次 GPU 组结束后均查到显存已用 0 MiB。未启动 VMware，未替换日用程序和镜像。

## 结果

每种并发度先预热 8 token，再正式跑 3 轮，每请求最多 64 个输出，贪心解码。模型加载和服务初始化在计时区间外，每轮新建服务，前缀缓存未命中。全程速度是批内总输出除以批耗时。首字和解码速度先取批内各请求中位数，间隔 P95 取本轮所有请求各自相邻输出的间隔合并后的第 95 百分位，含同一批验证后一起发出的 token。各列最后分别取三轮中位数。单路第二题是论文摘要，多路第二题换成树叶变黄，不能直接把多路结果除以单路作为同负载加速比。

| 后端 | 请求 | 输出数 | 全程合计 tok/s | 首字 ms | 每路解码 tok/s | 间隔 P95 ms | 前向次数 | 采纳数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Packed | 单路天空 | 64 | 93.993 | 54.463 | 100.568 | 10.155 | 65 | 0 |
| Packed | 单路摘要 | 25 | 75.295 | 92.738 | 104.583 | 9.899 | 28 | 1 |
| Packed | 2 路 | 110 | 165.731 | 81.827 | 106.721 | 9.958 | 67 | 0 |
| Packed | 4 路 | 238 | 276.856 | 150.265 | 88.590 | 14.340 | 72 | 2 |
| Packed | 8 路 | 494 | 331.764 | 295.519 | 53.509 | 19.505 | 82 | 0 |
| Tensor | 单路天空 | 64 | 167.273 | 8.962 | 168.610 | 8.579 | 45 | 19 |
| Tensor | 单路摘要 | 25 | 168.898 | 13.505 | 178.423 | 8.510 | 17 | 9 |
| Tensor | 2 路 | 123 | 287.196 | 12.782 | 150.354 | 8.866 | 49 | 28 |
| Tensor | 4 路 | 251 | 454.378 | 18.873 | 120.576 | 9.218 | 60 | 21 |
| Tensor | 8 路 | 507 | 830.221 | 31.104 | 108.700 | 9.370 | 64 | 0 |
| CPU | 单路天空 | 64 | 27.199 | 84.724 | 27.843 | 51.076 | 48 | 16 |
| CPU | 单路摘要 | 25 | 23.026 | 145.573 | 25.459 | 48.616 | 21 | 5 |
| CPU | 2 路 | 111 | 38.397 | 159.922 | 22.398 | 49.462 | 59 | 6 |
| CPU | 4 路 | 239 | 69.607 | 354.255 | 20.470 | 52.542 | 65 | 2 |
| CPU | 8 路 | 495 | 124.766 | 646.901 | 18.969 | 54.237 | 66 | 0 |

三组各 48 条正式输出，按后端、并发度、题号和轮次与 [12 月 16 日存档](benchmark/results.json) 比较，144/144 条 token 序列完全一致。Packed 与 Tensor 互比单路 6/6 一致，8 路 18/24 一致。两条 GPU 路径默认 FP32 KV，CPU 使用 FP16 KV，激活和数学内核也有区别。输出一致性不能证明答案质量。未测真实键盘到屏幕时间、长短请求互扰、功耗或跨引擎排名。

| 后端 | 启动与退出时间（本地） | 投影行数 CPU / GPU | CUDA 图数 / 重放次数 | 进程工作集峰值采样 MiB |
|---|---|---:|---:|---:|
| Packed | 10:11:39 至 10:11:59 | 0 / 4,933,655,106 | 8 / 1,016 | 2,562.0 |
| Tensor | 10:12:02 至 10:12:14 | 0 / 8,076,208,756 | 10 / 719 | 2,553.5 |
| CPU | 10:12:17 至 10:13:02 | 5,595,134,822 / 0 | 无 | 2,573.3 |

工作集来自进程运行期间每 250 ms 读取的 PeakWorkingSet64，含文件映射，不代表显存峰值。GPU 的分词、调度和回传仍由主机参与。CPU 启用了 12 个投影线程、小批上限 8、调用者绑核、AVX-512 VNNI、2,545,867,520 字节重排权重、分组 QKV、融合 SwiGLU 和预测窗口 3。预取深度 3，热路径无文件分块等待。

## 修改依据与下一步

1. **Packed 优先降低首字等待。** [本轮改动](../aios-inference/src/host/resident.rs#L1100)让同一归一化输入的 Q/K/V 和 gate/up 各打包一次，每次完整前向少 36 × (2 + 1) = 108 次打包内核调用，并复用固定层的 CUDA Graph。已有关闭开关和捕获失败回退。此前 [交替对照](../output/host-opt-20261216-a/packed-abccba.log) 按 ABCCBA 顺序，每组两次启动，每次三轮。A 为存档版，B 为试验版，C 为试验版关图。天空题三组中位数依次 82.15、102.30、94.66 tok/s。A 的两次启动明显波动，不能把差值当稳定收益。下一步在 [Packed 层计算](../aios-inference/src/host/resident.rs#L735) 和 [词表选取](../aios-inference/src/host/mod.rs#L508) 之间保留隐藏态在 GPU，复现现有归一化和量化顺序，再扩展当前 8 位置的预填充上限。单路天空题有 16 个输入，Packed 需分两次处理。
2. **Tensor 优先减少前向次数。** 天空题同样输出 64 个 token，Packed 65 次前向，Tensor 45 次且验证采纳 19 个。全程耗时之比可拆成 65/45 × (680.905/65)/(382.607/45) ≈ 1.78。此分解含输入处理，不能当作单内核加速。此前 [8 题单路预测实验](../output/host-opt-20261216-a/baseline.log) 在首组预热后，窗口 0、2、4、8 分别为 113.13、125.77、139.83、154.36 tok/s，每轮 507 个输出一致。保留 8 作为基线，用每毫秒验证通过的输出数选择候选。下一步评估将嵌入和词表选择加入图，按位置数和实际输出头数校验图键。另可让 Tensor 控制台沿用 [tensor_state](../aios-inference/src/host/mod.rs#L34)，消除普通 [server_state](../aios-inference/examples/ask.rs#L50) 中 36 × 1024 × 2 × 1024 × 2 = 144 MiB 的主机 KV 数组，单独验证进程占用。
3. **CPU 优先处理并发首字。** 8 路首字中位数 646.90 ms。先试 [宽预填充](../aios-inference/src/core.rs#L1096) 的临时缓冲区复用、短请求优先完成和分块预算。5 至 8 位置的 [Q6 投影](../aios-inference/src/host/transposed.rs#L971) 及 [词表选取](../aios-inference/src/host/transposed.rs#L1678) 对同组权重拆成两批处理，可试按更小的 K 分块共享解包，检查寄存器溢出和缓存命中。此前 [CPU ABBA](../output/host-opt-20261216-a/cpu-abba.log) 的小任务串行化加 FP16 读取改动组合使天空题 26.79 降至 25.75，摘要 23.20 降至 22.22 tok/s，已撤回。没有单独归因。

## 复现与证据

[运行脚本](../output/host-opt-20261216-a/run-sequential.ps1) · [Packed](../output/host-opt-20261216-a/serial-20261216-101139/packed.log) · [Tensor](../output/host-opt-20261216-a/serial-20261216-101139/tensor.log) · [CPU](../output/host-opt-20261216-a/serial-20261216-101139/cpu.log) · [汇总](../output/host-opt-20261216-a/serial-20261216-101139/summary.json) · [构建散列](../output/host-opt-20261216-a/final-hashes.log)。这些日志与脚本在本机 output 目录。模型 SHA-256 为 `3605803B982CB64AEAD44F6C1B2AE36E3ACDB41D8E46C8A94C6533BC4C67E597`，正式 report.exe 为 `A9296824A635BD29F8ECEC630537BB9944C4BD9D26EAE2B928691AD3AA5A9886`。

```powershell
$env:RUSTFLAGS='-C target-cpu=native'
$env:CARGO_TARGET_DIR=Join-Path $PWD 'output/host-opt-20261216-a/target'
cargo build --locked --offline --release --manifest-path aios-inference/Cargo.toml --features host --example report --example ask --example scale
./output/host-opt-20261216-a/run-sequential.ps1
cargo test --locked --offline --manifest-path aios-inference/Cargo.toml -j 2 --no-default-features -- --test-threads=1
cargo test --locked --offline --manifest-path aios-inference/Cargo.toml -j 2 --all-targets --features host -- --test-threads=1
```

[无默认特性](../output/host-opt-20261216-a/no-default.log) 34 项通过。[host 和全部目标](../output/host-opt-20261216-a/host.log) 63 项通过、22 项按原标记忽略，均无失败。下一轮先测 Packed 的回传等待，固定相同设备、精度、输入与输出，检查首字、间隔和逐 token 一致性。
