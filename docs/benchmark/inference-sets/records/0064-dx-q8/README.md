# 0064 独立引擎全 Q8 词表投影

沿用 0063 全 Q8 的 8 线程、88 槽、MTP 和 CPU 专家。词表投影改用自研 D3D12 计算，按 32 行重排 Q8，保留 VNNI Q16 的激活量化和 16 路累加次序。要求逐位对照，单路逐题校验后再评估。

## 实现与证据

只在独立引擎中开发。主模型、草稿均使用 Q8，AIOS_CPU_RESIDUAL_DIR=off，8 个工作线程、88 个专家槽、FP32 KV、VNNI Q16、动态 MTP，所有宽度相同。设备为 Ryzen 9 8945HX、32 GiB DDR5-5200、RTX 5070 Laptop 8 GB。GPU 负责 Q8 词表投影与组内取最大，CPU 选出最终词并负责其余推理。未做纯 GPU 推理。

- [独立入口](../../../../../aios-inference-lab/README.md)从 dc99050 只读提取 AIOS 共享 CPU 模块。[打包](../../../../../aios-inference-lab/src/host/qwen4/dx12/mod.rs)按 32 行交错、每块补齐为 36 字节，完整保留所有 Q8_0 有符号权重与半精度尺度。[着色器](../../../../../aios-inference-lab/src/host/qwen4/dx12/stripe.hlsl)按 Q15 激活的相邻两项乘加，保持 AVX-512 的 16 路累加、折叠顺序和相等取最后规则。GPU 上的一个词表权重缓冲区为 572129280 字节（545.625 MiB），不代表总显存占用。[上传和执行](../../../../../aios-inference-lab/src/host/qwen4/dx12/backend.cpp)复用 288 MiB 上传区，分块写入，返回每 128 行的最优分数和索引。
- [第一次构建](build1.txt)着色器循环无法静态展开。将归约拆成固定 8、4、2、1 四步，[第二次构建](build2.txt)通过，存在循环变量遮蔽警告。更名后[第三次构建](build3.txt)通过。两个版本都用 0063 前 4 题验证，每次 75 个预测位置，各核对 18,624,000 个分数，逐位相同，[最终输出也一致](verified-b.json)。校验时有额外 CPU 复算，不计入测速。
- [首次可运行版本摘要](freeze.csv)、[测速版本摘要](freeze3.csv)、[源码摘要](source.sha256)、[程序与自研 DLL 的导入表](dependents3.txt)。运行时在 [q8-h-short-a](q8-h-short-a.txt) 进程中抽取[已加载模块](q8-h-short-a-modules.txt)，61 项包含本地 aios_dx12.dll、系统 D3D12、DXGI 和驱动，未检出 CUDA、cuBLAS、cuDNN、TensorRT、ONNX、PyTorch 推理模块。两次 nvidia-smi 读数是整卡单点记录，未测显存峰值或平均利用率。沙箱内不可见其他进程，首次查询未取得模块清单，随后通过指定实验 PID 只读获取。

## 测速与判定

每个标签对应一个新进程、原始同名 txt 和首行配置。先跑 [0062 两道长回答](../0062-cpu-transfer/reply.tsv)，上限 128。新题用 `node tools/New-InferenceSet.cjs dxq864` 生成 [0064 独立题](../../0064-dxq864.tsv)，保留原顺序，统一为 [32 题 × 16](short.tsv)。b 表示 CPU，h 表示 GPU 词表，hp 再加预读一个专家，hv 做逐位复算。按 tag 顺序串行运行，未清系统文件缓存。生成速度按波次首字之后的输出数之和除以解码时间之和，含输入吞吐计入整波次时间，不含进程启动、模型加载和 GPU 初始化。另列进程墙钟时间，首次请求与稳态不得混用。

1. [长回答四轮](reply.json)按 b/h/h/b 顺序，CPU 11.57、11.74，GPU 11.90、12.17 token/s。两轮合并 11.655 → 12.032（+3.23%），含输入 8.847 → 9.017，[四次配对](paired-reply.json)解码均提速。首字均值 2.864 → 2.918 秒。含启动的进程耗时 CPU 24.91、24.31 秒，GPU 28.28、26.10 秒。两道题样本小，不支持泛化。
2. [单路短题](combo.json)按 b/h/hp/b 顺序，CPU 10.74 与 11.36，GPU 10.96，GPU 加预读 11.12。组合预读有效 3870/6078，等待 23.54 秒，单 GPU 词表 25.90 秒。组合改善落在两次对照波动范围内，暂无可靠短题收益。

3. [多路正反复测明细](comparisons.json)保留每轮首字、波次间隔 P95、输出数、进程峰值工作集、初始化与墙钟时间。下表两轮按总 token 数除以总时间合并。每轮均为 32 个新请求、每题 16 个输出，去掉首字后为 480 个解码 token。并发列均为各路合计。

| 路数 | CPU 解码 | GPU 词表解码 | CPU 含输入 | GPU 词表含输入 | CPU 进程均时 s | GPU 进程均时 s |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 13.625 | 13.319 | 6.324 | 6.233 | 82.84 | 87.08 |
| 4 | 15.597 | 15.177 | 6.973 | 6.784 | 75.36 | 80.39 |
| 8 | 14.522 | 14.126 | 6.907 | 6.530 | 75.90 | 84.17 |

每个宽度内的 token、停止原因和输入一致。CPU 4 路在本组总吞吐最高，首字中位数两轮为 4.88、5.31 秒。CPU 8 路为 9.54、10.41 秒。GPU 分担词表没有解决主体专家读等待，加载和同步成本仍在。保留可选路径，默认关闭。未达单路 15、多路 25，未验证全 GPU、跨精度质量、超长上下文、并发取消或与外部引擎同机排名。

## 复现

从仓库根目录在 Windows x64 运行。校验结果参见 [portable.txt](portable.txt) 和 [native.txt](native.txt)。普通构建检查通过，原生 release 单元测试 83 通过、0 失败、6 忽略（离线转换、校准及稀疏分析专用）。普通检查有 Mutex 未使用警告，原生测试有 submitted_tokens 未使用警告。

```powershell
$d='docs/benchmark/inference-sets/records/0064-dx-q8'
.\tools\Build-Qwen4Dx.cmd
if ($LASTEXITCODE) { throw 'Build failed' }
node "$d/run.cjs" q8-hv-quick-b q8-b-reply-a q8-h-reply-a q8-h-reply-b q8-b-reply-b q8-b-short-a q8-h-short-a
node "$d/run.cjs" q8-hp-short-a q8-b-short-b q8-b-two-a q8-h-two-a q8-h-four-a q8-b-four-a q8-b-eight-a q8-h-eight-a
node "$d/run.cjs" q8-h-eight-b q8-b-eight-b q8-b-four-b q8-h-four-b q8-h-two-b q8-b-two-b
node "$d/report.cjs"
cargo check --manifest-path aios-inference-lab/Cargo.toml --offline --locked --target-dir output/35-lab-portable
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --manifest-path aios-inference-lab/Cargo.toml --target-dir output/35-lab-dx --release --offline --locked
```

以上为原始命令。复核存量结果只需 report.cjs，复跑须使用新的标签尾缀以免覆盖。使用 [check.cjs](../0063-lab-q8/check.cjs) 比对所有标签，另用 [paired.cjs](../0063-lab-q8/paired.cjs) 对单路长回答按请求配对。逐位校验的 hv 标签与测速分开，不能纳入平均。
