# Qwen3 4B 与 0.6B 的自研 DX12 词表投影

在 9330a8a 的 AIOS Lab 通用入口上补齐两份 Qwen3 GGUF 的 CPU＋GPU 混合推理。[上一版](../20261221-general-lab/README.md)只有 CPU 路径。原引擎目录和 dev 分支保持冻结。只对 Windows 宿主机负责，未改动来宾或旧 CPU、CUDA 引擎。

## 可验收范围

| 测试 | Qwen3-4B-Instruct-2507 Q4_K_M | Qwen3-0.6B Q4_K_M |
|---|---|---|
| 0054 固定题，单路 16 token | [32/32](4-verify.txt) | [32/32](06-verify.txt) |
| 同题分组，2、4、8 路各一批 | 14/14 路 | 14/14 路 |
| 全词表逐位检查 | [115,319,424 个分数一致](4-verify.err.txt) | [115,319,424 个分数一致](06-verify.err.txt) |
| 首 token 停止、参数错误、文字回放、批次错误 | [6/6](4-edge.txt) | [6/6](06-edge.txt) |
| 新题 0083 同步批处理与单路 | [原始汇总](../../inference-sets/records/0083-gguf-dx/4-report.json) | [原始汇总](../../inference-sets/records/0083-gguf-dx/06-report.json) |

[固定题脚本](fixed.cjs)从 [0054](../../inference-sets/records/0054-gguf-resident/ids.tsv) 读取 32 道原题，对照上一版 Lab 的 [4B](../20261221-general-lab/final/4.txt) 和 [0.6B](../20261221-general-lab/final/06.txt) 全部生成 ID。多路用原题的前 2、4、8 题。每个模型生成 736 个 token，含不同长度预填充的中间投影共 759 个向量，每个向量有 151936 个分数。每个分数比较 FP32 位模式，另行核对 GPU 分组归约后的胜出 ID 与 CPU 选词结果。差异即失败。测试验证计算一致性，未评价回答的事实准确率，也没有测困惑度。

[边界脚本](edge.cjs)强制第一个已知生成 ID 为停止 ID，断言只返回该 token 并只投影一次。另测非法后端、真实文本“介绍下共振。”与历史文本一致、空路、9 路及批处理指定停止 ID 被拒绝。每个用例在同目录保存参数、返回码、标准输出和标准错误。批次固定长度，不支持中途取消或插入请求。

[0083 速度、逐题差异和复现](../../inference-sets/records/0083-gguf-dx/README.md)在关闭逐分数验证后另测，记录每一轮。实测按 4B、0.6B、35B 串行。4B 未启用 0.6B 草稿。这些结果不覆盖全 GPU、长上下文极限、第三方引擎排名或虚拟机。

## 计算与依赖

- Windows x64，Ryzen 9 8945HX、32 GB、RTX 5070 Laptop 8 GB。两个模型均使用 8 线程、matrix 布局、FP16 分页 KV、贪心生成。独立进程加载每个模型，进程内连续请求，清空各自 KV。
- CPU 执行嵌入和 Transformer 层。[Rust](../../../../aios-inference-lab/src/host/qwen4/dx12/head6.rs)按 32 行重排 Q6_K 词表，将六位有符号权重无损展开到字节，保留组缩放和半精度块系数。4B 与 0.6B 分别上传 419343360 和 167737344 字节。激活拆为两个有符号字节，原值等于低位加高位乘 256。
- [HLSL](../../../../aios-inference-lab/src/host/qwen4/dx12/head6.hlsl)使用打包整数点积和 64 位块累加，按 CPU 顺序进行 FP32 缩放，编译启用严格浮点。每 128 行取最大值，跳过 ID 151644，同分取较小 ID。正常路径只回传每组分数及 ID。CPU 做最终选择。只有核对模式额外取得完整 GPU 分数并计算 CPU 参照。
- [静态依赖](dependents.txt)和 0083 的进程模块抽样未见 CUDA、外部计算或推理框架。GPU 用系统 D3D12 和 DXGI，着色器由 Windows SDK 的 dxc 编译，nvidia-smi 仅作外部采样。显式选择 DX12 后遇到不支持的设备或模型会报错。
- [候选源码、文件与模型 SHA-256](freeze.csv)。新程序的通用模型模块从 dc99050 的自研 CPU 实现独立复制后修改，原目录未动。共享 DX12 后端保留原来的 dx_run_v3，另导出 dx_run_q6。两种入口通过参数校验后分别选择着色器。

## 命令与证据

仓库根目录运行。新实测应在独立副本中使用新的输出目录，脚本以独占方式新建原始证据文件。下方带 --check 的命令只核对已有日志。

```powershell
tools/Build-Qwen4Dx.cmd general
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --release --locked --offline --manifest-path aios-inference-lab/Cargo.toml --target-dir output/aios-lab
$d='docs/benchmark/records/20261221-gguf-dx'
foreach ($size in '4','06') {
    node "$d/fixed.cjs" $size --check
    node "$d/edge.cjs" $size --check
}
node "$d/regression35.cjs" --check
```

[构建](build1.txt)成功。[自动化测试](test1.txt)合计 112 通过，0 失败，6 忽略，忽略项不计入通过。首次 [4B 探测](probe4.txt)使用下面的命令，9 次调用、13 向量、1975168 个分数匹配。

```powershell
$env:AIOS_LAB_GGUF_DX12='verify'
$env:AIOS_CPU_TILE_MODE='matrix'
$env:AIOS_LAB_TIMING='1'
$id=Get-Content docs/benchmark/inference-sets/records/0054-gguf-resident/ids.tsv -First 3
 @($id[0],($id[1..2] -join '|')) | & output/aios-lab/release/aios-lab.exe generate models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf 4 8
```

[35B 回归](regression35.cjs)沿用上一版 [全 Q8、10 线程、K42、MTP 配置](../20261221-general-lab/final/35.json)。核对 [4 题输入、输出、停止原因与文字](35.txt)和[词表、专家执行计数](35.err.txt)。4/4 通过，词表 37 次调用，热点专家处理 29195 个向量。仅回归共享 DLL 的实际路径，未重测 35B 的速度或其他精度。
