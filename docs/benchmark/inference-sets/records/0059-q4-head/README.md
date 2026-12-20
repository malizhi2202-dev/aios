# 0059 35B 全 Q4 CPU 与 GPU 词表投影 · 2026-12-20

基线 dev c9cb4a0，沿用 0057 8 线程单路、16 token 预算。先对比 CPU 8/12 线程，再固定 8 线程只卸载 lm_head 到 GPU，额外核对完整 logits。构建后冻结再生成题集。

首组 8/12 线程解码 20.61/24.63，追加 12 线程同题短输出、0050 连续解码回归与 0059 四路原长度混合，检查卸载是否随 CPU 配置与负载变化。从仓库根目录运行下列命令。每一档独占运行。

```powershell
$d='docs/benchmark/inference-sets/records/0059-q4-head'
node "$d/run.cjs" a8 b12 c12 d8 check g1 g2 e8
node "$d/run.cjs" f12 g12 g12b h12 cpu12long g12long g12blong cpu12blong cpu12x4 g12x4
```

## 环境与实现

存档时仅去掉生成 PTX 的末尾空行，散列对应测试时的 NVRTC 原始输出。补丁用 `git apply --unidiff-zero`，仅包含性能测试当时的受跟踪源码差异。

在 c9cb4a0 上的已跟踪文件改动见 [host.patch](host.patch)。配套新增 [Rust 入口](../../../../../aios-inference/src/host/qwen4_head.rs)、[CUDA 内核](../../../../../aios-inference/src/host/qwen4_head.cu) 和 [PTX](../../../../../aios-inference/src/host/qwen4_head.ptx)，参见 [源文件与题集散列](sources.csv)。

- Windows 11，Ryzen 9 8945HX，32 GB RAM，RTX 5070 Laptop 8151 MiB，驱动 617.71。宿主机原生程序。程序、模型索引、生成器及 CUDA 文件的 SHA-256 见 [frozen.csv](frozen.csv)。保留 [构建记录](build.txt)。
- Qwen4-35B-A3B 主模型及 MTP 都用 Stripe16 Q4，FP32 KV，VNNI Q16，全量共享，每层 256 个专家槽。mmap 按需，预读关闭，无公共前缀、残差或显式绑核。每档重启进程，档内复用模型，独立上下文，分块预填充，联合解码，自动深度上限 4。未清 Windows 文件缓存，不能判定物理页全热或全冷。
- 每档日志首行记录实际命令与 AIOS 环境变量，其他 AIOS 变量清空。启动行检查 `waves`、`threads`、`weights=All`、`mtp=true`、`joint=true`、`requested=off`。GPU 日志还检查初始化字节数及退出时调用计数。
- 可选实现只卸载主模型词表输出层。GPU 保留 286064640 字节权重，另有工作区和驱动占用。CPU 仍保留一份以供草稿使用。CPU 量化后每位置上传 2560 字节，CUDA 按原块顺序用 dp4a 累加，回传 993280 字节 FP32 分数，CPU 选词。专家、注意力及 MTP 仍在 CPU。计算与传输分项时间、GPU 峰值、频率和功耗未测。

## 构建与重放

从仓库根目录执行。PTX 已随源文件提供，只有修改内核才需要重新生成。第一次调用 NVRTC 时找不到内置 DLL，见 [失败输出](nvrtc.txt)。将同目录加入当前进程的 PATH 后重新生成成功，见上方 PTX 散列。编译使用本机安装的 NVRTC 13.0，推理直接调用 CUDA Driver API。

```powershell
$env:RUSTFLAGS='-C target-cpu=native'
# 可选，重建 PTX
$dll="$env:LOCALAPPDATA/Programs/Ollama/lib/ollama/cuda_v13/nvrtc64_130_0.dll"
$env:PATH="$(Split-Path $dll);$env:PATH"
Push-Location aios-inference
cargo run --offline --locked --release --features host --example build_ptx --target-dir ../output/resident-auto -- "$dll" --qwen4-head
Pop-Location
cargo build --manifest-path aios-inference/Cargo.toml --offline --locked --release --features host --example qwen4 --target-dir output/35-hybrid
```

冻结后用 `node tools/New-InferenceSet.cjs head59` 生成 [0059 原题](../../0059-head59.tsv)，种子 head59，格式 v3。32 题分词后 27–48 token。保留题序和题面，单路短测 [short.tsv](short.tsv) 统一设 16，校验 [verify.tsv](verify.tsv) 取前两题。另用 [0050 固定回归题](../0050-accept/long.tsv) 单路上限 256。四路用 0059 原始 16/32/48/64 混合上限，每四题一组。此入口只接收题号、长度和题面，未验证工作区隔离、取消、来宾行为或回答质量。

[run.cjs](run.cjs) 以独占创建方式保护日志。复跑请先将脚本复制到同级新目录，沿用原始题集。核验已归档日志可直接执行下列命令。

```powershell
$d='docs/benchmark/inference-sets/records/0059-q4-head'
node "$d/check.cjs" a8 b12 c12 d8 check g1 g2 e8
node "$d/check.cjs" f12 g12 g12b h12
node "$d/check.cjs" cpu12long g12long g12blong cpu12blong
node "$d/check.cjs" cpu12x4 g12x4
```

## 读数

[check.cjs](check.cjs) 按题号核对输入、输出 token 序列和停止原因。解码吞吐为各批首字后生成量之和除以对应时间之和。全程吞吐含预填充，按各批最后完成时间加总，排除进程初始化，含启动的外部墙钟秒数另见 JSON 的 wall。四路均为总吞吐。TTFT 取每题首字的上中位数，同批共享首字时刻。gap95 是首轮后每个推测解码步骤耗时的 P95，一个步骤可能产出多个 token。peak 为进程峰值工作集 GiB，cpuSec 为各进程末次记录的累计 CPU 秒数之和。

### CPU 线程与 8 线程混合

[原始汇总](results.json) 按运行顺序列出全部单次读数。每档 32 题，全部输出 512 token，逐题一致。两组对照共用 d8，因此两行的 8 线程基线不同。

| 对照 | 纯 CPU 解码 → 候选 | 全程 → 候选 | 首字中位数 ms | 步骤 P95 ms |
|---|---:|---:|---:|---:|
| a8,d8 对 b12,c12 | 22.82 → 24.05 (+5.42%) | 10.16 → 10.61 | 916 → 897 | 128 → 110 |
| d8,e8 对 g1,g2 | 25.87 → 24.20 (−6.49%) | 11.53 → 11.14 | 807 → 830 | 99 → 133 |

首轮 8/12 线程为 20.61/24.63，反向 12/8 线程为 23.51/25.55，方向反转。之后 e8 达到 26.21。首轮受系统状态影响的程度未知，保留 8 线程默认值。8 线程 GPU 每轮 301 次调用覆盖 586 个位置，额外的 [verify 校验](check.txt) 18 次覆盖 33 个位置，8194560 个分数逐位一致，未把重复计算的校验计入测速。

### 12 线程与长输出复核

[短输出](short12.json) 两个方向均回落。[256 token 固定题](long12.json) 两个方向的混合解码均快于纯 CPU，含启动的两次进程总耗时则为 CPU 34.63 秒、混合 34.76 秒。两轮 CPU 解码分别为 17.93 和 20.65，GPU 为 22.02 和 21.36。此题 67 个输入 token，所有输出逐个一致。为验证摊薄初始化后是否仍有收益，追加默认 8 线程同进程重复两次，使用同题独立上下文和相反顺序，单列重复请求成绩。

| 负载 | 纯 CPU 解码 → 混合 | 全程 → 混合 | 首字中位数 ms | 步骤 P95 ms |
|---|---:|---:|---:|---:|
| 12 线程单路 16 | 24.13 → 22.81 (−5.47%) | 10.72 → 10.12 | 880 → 915 | 112 → 139 |
| 12 线程单路 256 | 19.19 → 21.69 (+12.99%) | 16.44 → 18.49 | 2397 → 2135 | 127 → 114 |
| 12 线程四路混合 | 29.81 → 30.26 (+1.50%) | 19.58 → 19.36 | 2842 → 3219 | 195 → 202 |

[四路混合](mix12.json) 单轮双方各 1236 个 token，逐题一致，首字变慢。上述追加的 8 线程同进程重复计划在启动前中止，需求改为优先探索 GPU，未取得重复数据。保留可选开关，默认关闭。当前结果无法证明普遍提速。

普通构建 [cargo check --features host --examples](portable.txt) 通过，有原有未用导入警告。原生库测试[首次编译失败](tests.txt)，补齐仅测试用 sparse.rs 构造器的可选字段后，[重跑](tests-retry.txt) 97 通过、30 忽略。命令为 `cargo test --manifest-path aios-inference/Cargo.toml --locked --offline --features host --release --target-dir output/35-hybrid --lib`，RUSTFLAGS 同上。
