# LAB-IQ3-02

Windows 8945HX、32 GB、RTX 5070 Laptop 8 GB。d55cf4a 加 0087。检查同一 GSQ-RCO 头部，扩展 GGUF 类型 21，与已有类型 18 组合。先检验 7、13 层与 BF16 的权重排列、尺度和余弦，再合入 37 层做对照。命令 node aios-inference-lab/gsq.cjs fetch 7,13，tools/Build-Qwen4Dx.cmd general，cargo test --release --locked --offline --manifest-path aios-inference-lab/Cargo.toml --target-dir output/aios-lab。默认关闭。

## 权重和实现

[固定 GGUF 版本的分层布局](../../../../aios-inference-lab/gsq-layout.json)保存主模型 40 层 120 个路由专家张量的 GGUF 类型、字节偏移、长度。通过 `node aios-inference-lab/gsq.cjs` 与 0087 的头部逐项核对。[20 层](layout.txt)只含类型 18、21，当前实现可识别它们的三种布局。实际运行只用了层号 7、13、37，其余 17 个兼容层还未下载测试。另 20 层至少缺一种解码格式，启动显式拒绝。

* 类型 18 为 IQ3_XXS，每块 98 字节，偶校验符号。类型 21 为 IQ3_S，每块 110 字节，512 个四维格点，独立符号和四位局部比例。每块均有 256 个权重。码本数值来源见 [NOTICE](../../../../aios-inference-lab/NOTICE)。Rust 与 HLSL 的计算、调度由 Lab 实现。
* 初次下载中途连接断开，保留[失败日志](fetch.txt)。降低到 6 个连接，重试间隔按次数递增，分别续传 [7](fetch7.txt) 和 [13](fetch13.txt)，第 37 层复用 0087。命令为 `node aios-inference-lab/gsq.cjs fetch 7`、`node aios-inference-lab/gsq.cjs fetch 13`，通过系统代理。完整性证据是所取区间的本地 SHA-256、长度、原始 BF16 对照，未校验整包。
* 运行同目录 `node audit.cjs 7 --sample` 抽查[第一块文件中的首个专家](sample.txt)。再运行 `node audit.cjs 7` 和 `node audit.cjs 13`，逐一比较与本地 BF16 对应的矩阵，记录层号、投影、专家、元素数、余弦相似度和范数比。判定与 0087 相同，余弦须超过 0.9，范数比介于 0.8 和 1.2。码本数据共用，标量解析独立实现。
* 首次 CPU [构建](build1.txt)与[测试](test1.txt)，随后加入 D3D12 的[构建](build2.txt)与[测试](test2.txt)，两次库测试均为 120 通过、6 忽略，另有 2 项通过。测试设置 RUSTFLAGS=-C target-cpu=native。

## GPU 功能验证

GPU 按 32 行重排，逐块把 FP16 比例移至末尾并补齐四字节。常驻显存的数据包含格点表。CPU 分别算 SiLU、乘上 up 向量和按路由顺序加权。开启 AIOS_LAB_GSQ_VERIFY=1 时，CPU 对同一输入重算每个投影并逐值比较 FP32 位模式，首个不一致即停止。验证只针对被替换层，其他层的 Q8 热点专家及词表未开启逐位检查。日志 gsq_gpu_vectors 按层计数，每个向量核对 512 + 512 + 2,048 个值。CPU 专家路径另记 expert_calls。

所有运行在仓库根目录，以 `node docs/benchmark/records/lab-iq3-02/run.cjs` 加下表参数启动。脚本保留每次环境变量、模型和程序摘要、命令行参数、原始输出及同名 CSV 采样。单次实验结束后再启动下一次。下载期间的功能测试耗时不用于测速。

| 参数和原始日志 | 说明 |
|---|---|
| [verify37 37 verify 36 1](verify37.txt) | 0068 固定 4 题单路，3,465,216 个投影值相同 |
| [verify7 7,37 verify 36 2](verify7.txt) | 同 4 题双路，6,930,432 个值相同 |
| [oldbase off cpu 36 1 old](oldbase.txt) | 原 0087 的 32 题，全 Q8 复测 |
| [oldcpu7 7,37 cpu 36 1 old](oldcpu7.txt) | 第 7、37 层路由专家在 CPU，其他层走 Q8 热点 |
| [oldgpu7 7,37 verify 36 1 old](oldgpu7.txt) | 两层改用 GPU，45,957,120 个值相同 |
| [wide7 7,37 verify 36 8 old](wide7.txt) | 两层八路，45,268,992 个值相同 |
| [oldcpu13 7,13,37 cpu 36 1 old](oldcpu13.txt) | 三层 CPU 结果出现新增失败，保留原判定 |
| [oldgpu13 7,13,37 verify 36 1 old](oldgpu13.txt) | 三层改用 GPU 验证投影 |

[第 7 层逐矩阵检查](audit7.tsv)和[第 13 层逐矩阵检查](audit13.tsv)共 1,536 个矩阵，最小余弦分别为 0.983539、0.961657。第 13 层混合两种格式。7、13、37 层首次本地分片摘要已固化，见[复查](pinned.txt)。三层路由专家权重共 930 MiB，原始 AIOS Q8 数据为 2,448 MiB。GPU 另有重排、补齐、码本和其余层 Q8 热点，CPU 也保留一份原始数据。

复用 [0087 固定答案](../../inference-sets/records/0087-iq3/answers.json)。Q8 复测与 0087 原有 ID 和停止原因相同。替换 7、37 两层时，单路 CPU、GPU、八路 GPU 均为 28/32，112 个 ID。相对 Q8，8 号题省去句号，25 号题由英文说明截断改为 87，预期 987。这两题均为既有失败，未修复。三层组合在 5 号题把预期的 cba 包在反引号中，新增失败，严格匹配为 27/32。计划补跑 `only13 13 cpu 36 1 old`，保持原始 32 题和全部开关，验证单独使用该层能否复现这一格式变化。

## 结论

三层单路时 CPU 与 GPU 各 127 个输出 ID 和停止原因相同，GPU 校验通过 69,599,232 个投影值。见[逐题差异](compare.txt)，可用同目录的 `node compare.cjs oldbase oldcpu7 oldgpu7 wide7 oldcpu13 oldgpu13` 复核。三层与 Q8 的第 5 题差异在两种设备上均存在，未发现由 GPU 算术不一致导致的证据。

[只替换第 13 层](only13.txt)复测 28/32。用 `node compare.cjs only13` 核对，[新增失败为零](only13-check.txt)，只有第 8 题原有失败改变了措辞并达到长度上限。第 5 题在单独 13 层、7＋37 两层均通过，三层叠加时才观察到失败。未分别测 7＋13、13＋37，无法进一步归因到特定层对。保留可选实验，维持默认 Q8。速度另见[0088](../../inference-sets/records/0088-iq3/README.md)。
