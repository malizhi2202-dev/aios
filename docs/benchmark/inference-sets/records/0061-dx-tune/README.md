# 0061 35B 全 Q4 分配和并发调优

沿用 0060 的 Direct3D 12 构建和机器。默认 CPU，比较保留融合投影的 head、末段专家上 GPU、不同线程和批宽。目标是减少主机与显卡间的传输，在同序题集上同时核验输出和性能，重新测优选组合。使用 0060 的构建命令，目标目录 output/35-dx2。

## 机器、代码和测量

2026-12-20，dev 9337812 的工作区。Windows 11 家庭中文版 10.0.26300，平衡电源计划。Ryzen 9 8945HX，16 物理核、32 逻辑线程。2 × 16 GiB，内存标称 5600，系统报告配置为 5200 MT/s。RTX 5070 Laptop 8151 MiB，驱动 617.71。未调电压、频率或整机电源策略。使用引擎内置线程池和拓扑策略，不额外绑核。

- 权重及草稿均为 Qwen4-35B-A3B 的 Stripe16 Q4_0，固定分词器、关闭思考、贪心选词、专家映射、每层 256 槽、FP32 KV、分块预填充、联合 MTP 自动深度、全量共享。程序及模型索引散列见 [freeze.csv](freeze.csv)。[新题](../../0061-dx61.tsv) 由 `node tools/New-InferenceSet.cjs dx61` 在构建冻结后生成，种子 dx61，生成器 v3，32 题不重抽。保留原序，[筛选](tune.tsv) 用前 8 条，[完整对照](short.tsv) 用 32 条，预算统一为 16。筛选题包含在完整对照里，不是独立留出集。
- 自写 HLSL 将 CPU 路径同格式的 Q4 权重和 Q8 激活作四元整数点积，每 32 个分量恢复量化尺度。词表按 128 行一组在 GPU 取最大值，回传 1940 组分数和索引，CPU 按相同规则选词。每位置从 993280 字节缩至 15520 字节。0061 修正 0060 的 head 档拆分 CPU 融合投影的问题。把末段专家层按层分给 GPU，每层增加 432 MiB，路由后只计算被选中的专家。CPU 处理路由、SiLU、动态状态、其余层和 MTP。GPU 计算范围最大的流式方案见 [0060](../0060-gpu-experts/README.md)，尚未实现所有算子都在 GPU 的路径。
- 运行期间只启用 DX12 或纯 CPU。对测试 PID 40496 的 [模块抽查](modules.txt) 过滤 dxgi、d3d12、aios_dx、cuda、cudnn、cublas、llama 和 onnxruntime，命中自写 DLL 与系统显卡模块。首次通过沙盒查看 CIM 失败，随后用只读系统查询确认配置。显卡监测用 nvidia-smi 每 500 ms 采全设备数据，使用监测工具不会将模型运算交给 CUDA。CSV 保留无效读数，汇总排除包含非数值以及 GPU 占用超出 0–100% 的样本。驱动有 Unknown Error 和异常功率记录，不作能耗结论。采样峰值可能低于瞬时峰值。CPU 时间为程序末次给出的进程累计秒数，peak 为进程峰值工作集 GiB。
- [校验日志](head-8-1-10-verify.txt) 中 2560 个路由专家向量及输出层共 9105920 个投影值逐位匹配，核对分组选词，校验不计入测速。每档独立进程，档内独立问题，串行跑各档。没有清空系统文件缓存。对比脚本逐题校验输入 ID、输出 ID 和停止原因。这里只证明计算等价，未做来宾、取消、跨工作区或语义质量验收。

## 运行与复核

从仓库根目录使用 [构建脚本](../../../../../tools/Build-Qwen4Dx.cmd)，需要 VS 2022 x64 C++ Build Tools、Windows SDK 和 Rust。实验用 Windows SDK 10.0.19041.0 的 dxc、VS 17.14.45 编译 DLL，Rust 使用 `-C target-cpu=native`、host、release、offline、locked。参见 [原生构建日志](dxbuild1.txt) 和 [C++ 编译日志](cl.txt)。为防覆盖，复跑请把 [运行器](run.cjs) 复制到同级新目录并调整下列目录。标签依次表示设备分配、CPU 线程数、路数、GPU 专家层数、负载及轮次。pa/pb 复用 16 token 公共系统头，计入首批初始化，n 及其他无 p 标志者不复用。预读默认 off，0053 回归按原设置单列。复现命令与顺序如下。

```powershell
.\tools\Build-Qwen4Dx.cmd
$d='docs/benchmark/inference-sets/records/0061-dx-tune'
node "$d/run.cjs" head-8-1-10-verify head-8-1-0-tune head-8-1-6-tune head-8-1-10-tune head-12-1-0-tune head-16-1-0-tune head-32-1-0-tune head-12-8-0-tune head-16-8-0-tune head-32-8-0-tune head-16-8-10-tune cpu-8-1-0-tune cpu-16-8-0-tune
node "$d/run.cjs" cpu-16-8-0-short-pa head-16-8-10-short-pa head-16-8-12-short-pa head-16-8-0-short-pa head-16-8-10-short-pb cpu-16-8-0-short-pb cpu-16-1-0-short-pa head-16-1-10-short-pa head-16-1-0-short-pa head-16-1-10-short-pb cpu-16-1-0-short-pb head-16-2-10-short-pa head-16-4-10-short-pa head-16-8-10-short-n
node "$d/run.cjs" cpu-16-1-0-long-a head-16-1-10-long-a head-16-1-10-long-b cpu-16-1-0-long-b head-16-8-10-repro cpu-16-8-0-repro
node "docs/benchmark/inference-sets/records/0060-gpu-experts/compare.cjs" $d cpu-16-8-0-tune cpu-8-1-0-tune head-16-8-10-tune head-32-8-0-tune head-16-8-0-tune head-12-8-0-tune head-32-1-0-tune head-16-1-0-tune head-12-1-0-tune head-8-1-10-tune head-8-1-6-tune head-8-1-0-tune
node "$d/report.cjs" short long repro
```

## 结果

解码吞吐取所有批次首字后生成量除以对应总耗时。全程吞吐计入预填充，以各批最后完成时间加总。两项都不含进程启动。另列 wall，为包含启动和退出的一档外部墙钟秒数。所有并发性能为合计。TTFT 是各题首字上中位数，同批共享首字时刻。gap95 是推测解码步骤 P95，非逐个 token 的间隔。

[8 题筛选](tuning.json) 共 12 档，均匹配。仅 GPU 词表时，单路 8/12/16/32 线程分别 22.14/24.01/26.19/18.38，8 路 12/16/32 线程分别 40.15/45.75/36.97。16 线程加末 10 层后，8 路达到 49.34。这个数字仅用于选择候选。32 线程发生退步，未强推到所有运行档。

[32 题正式短测](short-report.json) 14 档，448 个回答，7168 个 token，逐题相同。单路和 8 路的主要对照均为 CPU 先跑、混合先跑各一次，合并时对每轮的生成量和时间分别求和。未报告统计显著性。

| 16 线程、公共头复用 | 解码 token/s | 全程 token/s | 平均含启动秒 | 轮数 |
|---|---:|---:|---:|---:|
| 单路 CPU | 23.59 | 13.28 | 41.23 | 2 |
| 单路 GPU 词表和末 10 层 | 25.95 | 14.35 | 41.22 | 2 |
| 2 路 GPU 词表和末 10 层 | 33.00 | 17.37 | 34.01 | 1 |
| 4 路 GPU 词表和末 10 层 | 38.99 | 18.93 | 32.86 | 1 |
| 8 路 CPU | 41.47 | 19.57 | 28.81 | 2 |
| 8 路 GPU 词表和末 10 层 | 44.10 | 20.74 | 30.97 | 2 |

单路解码 +10.02%，全程 +8.05%，含启动持平。8 路解码 +6.35%，全程 +5.97%，含启动慢 2.16 秒。8 路两次 CPU 为 39.25/43.96，候选 44.29/43.91，反向一轮没有领先。末 10 层的显存采样峰值 4918 MiB，末 12 层为 5782 MiB。末 12 层单次为 43.90，增加显存没有继续提高解码。末 10 层的 8 路不复用头为 44.31/17.28，首字中位数 4.69 秒，复用头两次为 3.37/3.18 秒。监测显示 GPU 利用率低，数据搬运与逐阶段同步仍需优化，不能声称已耗尽机器潜力。

[256 token 固定长题](long-report.json) 采用 0050 原题、关闭公共头，CPU 两次 19.43/21.47，混合 23.54/23.83。合并解码 20.39 → 23.68（+16.13%），含预填充 17.58 → 20.48，含进程启动平均 16.40 → 17.04 秒。四次输入和输出一致，不能由一个题目推断所有长文速度。

### 0053 同题 8 路回归

沿用 [0053](../0053-resident/README.md) 的 32 条原题、16 线程、每题 16 token、禁用公共头、Q4 预读、每 4 批采样、同进程预热整套后再跑两轮。每种模式独立启动。见 [三份日志逐题复核和各轮明细](repro-report.json)。原日志和两份新日志各 96 个回答，288 个请求和 4608 个输出 token 逐位置对应，停止条件一致。两次正式轮次共享同一个进程，不是两次独立冷启动。

| 8 路 | 预热解码 | 正式轮一 | 正式轮二 | 合并解码 | 合并全程 |
|---|---:|---:|---:|---:|---:|
| 0053 历史 CPU | 45.89 | 48.60 | 48.70 | 48.65 | 19.76 |
| 本版 CPU | 42.13 | 46.30 | 46.65 | 46.47 | 18.57 |
| 本版 GPU 词表和末 10 层 | 43.57 | 48.74 | 49.56 | 49.15 | 19.63 |

混合相对本版 CPU 解码 +5.75%，全程 +5.72%。相比历史 CPU 解码 +1.02%，全程 −0.65%。含启动、预读及预热的外部总耗时为混合 96.16 秒、CPU 94.97 秒。历史 CPU 与本版 CPU 也有差异，无法据此归因到某次提交。混合结束时 CPU 权重页采样 4754143/4929453，当前 CPU 结束值见 [CPU 日志](cpu-16-8-0-repro.txt)。未证明普遍领先。

### 构建验收

[普通构建](check-build.txt) 用 `cargo check --manifest-path aios-inference/Cargo.toml --locked --offline --features host --examples --target-dir output/35-check`，通过，保留非原生配置下已有的 Mutex 未用导入警告。[原生测试](test-native.txt) 用 `RUSTFLAGS=-C target-cpu=native` 和 `cargo test --manifest-path aios-inference/Cargo.toml --locked --offline --features host --release --target-dir output/35-dx2 --lib`，97 通过、30 忽略、0 失败。

[构建脚本复核](build-cmd.txt) 成功，[重建散列](rebuild.csv) 的 exe 相同，DLL 二进制散列有变化。实测程序保留在本机 output/35-dx2/frozen-0061。重建后用 `node "$d/run.cjs" head-8-1-10-verify-build gpu-8-1-0-verify-build mixed-8-1-0-verify-build` 及 `node "docs/benchmark/inference-sets/records/0060-gpu-experts/compare.cjs" $d head-8-1-10-verify head-8-1-10-verify-build gpu-8-1-0-verify-build mixed-8-1-0-verify-build` 核对三种模式。每档重算 GPU 投影且比较分组最大值，均通过。[输出对照](verified-build.json) 无差异，诊断时间不计作性能。未在重建的 DLL 上重跑全部性能组。

### 外部基准的边界

[akynte 的 Qwen4-35B-A3B 8 GB 笔记本测试](https://gist.github.com/akynte/4f252e4a9fa3e152f7351f19c6837fb8) 在 i7-13620H、61 GiB 内存、RTX 4060 Laptop 上给出 llama.cpp CUDA Q4_K_M、MTP 深度 3 的短请求单路 40.1 token/s。该记录的硬件、引擎、题集、KV 和量化均不同，只作参照。不能拿 AIOS 多路合计与其单路排名。未找到能直接读取本地 Stripe16 量化缓存的第三方对照引擎，没有同机外部排名依据。
