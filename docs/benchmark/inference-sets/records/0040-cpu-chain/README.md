# 0040 纯 CPU 补偿读取与动态 MTP

dev 354721f 工作区，Windows 8945HX 32 GB。沿用 [0039](../0039-cpu-joint/README.md) 的混合精度和跨路权重共享，禁用前缀，8 线程、每层 88 槽，FP32 KV，8 路以内独立请求。0039 的候选深度固定为 1，补偿随专家淘汰，未测计算需要时的阻塞。本次拟在相同输入下对照上一轮，独立保留补偿并延迟到切换通道才同步，按置信度和采纳反馈动态伸缩至 4 步。目标单路超过 12、8 路达到 20 t/s，逐 token 核对并复核标准题。命令为在根目录运行 run.ps1，先冻结程序后生成新题。

## 复现条件

[构建日志](build.txt)、[冻结摘要](frozen.txt)、[输入摘要](input.txt)、[新题](../../0040-0f04d2918c0d25b8.tsv)、[脚本](run.ps1)、[审计](analyze.cjs)、[合并和回归](review.cjs)。程序 SHA256 前缀 2f9be672b046，冻结后按 v3 生成器随机出题，种子 0f04d2918c0d25b8。ID 0–7、8–15、16–23、24–31 分别测 1/2/4/8 路，混合长短中英文，16–64 输出上限。轮内同一宽度的题序和参数相同，宽度间用题不同。每个配置每档独立新进程，首批冷启动，无预热，进程内仅权重、线程和缓存复用。独立状态，包含完整系统模板的前向，无前缀或用户历史共享。短请求退出后不补位。未测在线队列、取消、物理带宽、频率、GPU 或来宾。

[引擎说明](../../../../../aios-inference/README.md)。同程序四种配置，均为 AIOS_CPU_JOINT=1、AIOS_CPU_HEADER=0、AIOS_CPU_WEIGHT_SHARE=all、FP32 KV、混合专家及短词表 MTP，目标模型全词表贪心。基线使用 0039 的单步算法，本轮新增等待计数。同题复测避免跨轮硬件或负载变化造成误判。

| 配置 | AIOS_CPU_CORRECTION_CACHE | AIOS_CPU_WAVE_DEPTH |
| --- | ---: | ---: |
| base | 0 | 1 |
| cache | 1 | 1 |
| depth | 0 | 4 |
| both | 1 | 4 |

- [补偿](../../../../../aios-inference/src/host/qwen4/channel/guided/residual.rs)在受导引的 20 层中按层和专家编号保留已请求的块，仍由后台读取，每个块最多加载一次。全部加载时有效负载 1080 MiB，另有对齐开销。复用同一份内存。先计算 Q8 核心，再取补偿，保持原浮点累加顺序。queued 为已提交数，ready 为开始专家计算时已就绪数。diff_waits 和 diff_wait_ns 为取用时尚未就绪的次数与各线程经过加载或等待的累计时间，线程间有重叠。retained 记录基础权重重新加载时已有补偿的次数，并非每次都会用到。
- [预测](../../../../../aios-inference/src/host/qwen4/waves/joint.rs)在每个请求内按条件采纳率、当前候选分差、活跃路数和剩余输出长度决定是否继续。先给各路一个机会，最多 16 个位置，按分差选后续候选。首步门槛 1.5，第二步起分差要求随深度和并发提高，重用 DepthBudget 的条件采纳反馈。草稿用完即截断临时 KV。主模型同路按时间顺序验证，首个不匹配后从尾部逐个回滚，再用主模型隐藏状态补齐 MTP 历史。日志的 proposed 和 kept 各四项代表分位置的提交和采纳数，times 逐轮记录毫秒、活跃路数、总提案和采纳数。
- t/s 按实际输出数扣除每路首 token 再除以各批从首字到最后完成的总秒数，包含实际 EOS。未采纳的候选不计入吞吐。含输入速度包含整个提示处理和首字，排除模型加载。各路速率均值按各自完成时间计算。轮间隔 P95 是一次联合验证所需时间，可能一次交付多个 token。工作集按 Windows 进程峰值统计，包含草稿、专家、回滚与缓存。每次测量按请求核对输入、输出、解码计数和停止原因。

在仓库根目录使用全新证据目录复现。历史复测直接沿用 set.txt 指定的题集。

```powershell
$q='aios-inference/src/host/qwen4'
$d='docs/benchmark/inference-sets/records/0040-cpu-chain'
$b='output/cpu-0040'
New-Item -ItemType Directory $b
$env:RUSTFLAGS='-C target-cpu=native'
rustfmt +stable-x86_64-pc-windows-gnu --edition 2024 "$q/mod.rs"
cargo build --manifest-path aios-inference/Cargo.toml --offline --features host --release --example qwen4 *> "$d/build.txt"
Get-Content "$d/build.txt" -Tail 12
if($LASTEXITCODE){exit 1}
Copy-Item aios-inference/target/release/examples/qwen4.exe "$b/qwen4.exe"
Get-FileHash "$b/qwen4.exe","$q/*.rs","$q/channel/guided/residual.rs","$q/channel/guided/residual/tiles.rs","$q/model/schedule.rs","$q/waves/joint.rs","output/cpu-0037/residual/hashes.tsv","output/qwen4-mtp-q8-v1/hashes.tsv","tools/qwen4-cpu.cjs","tools/New-InferenceSet.cjs","output/qwen4-q8-v1/hashes.tsv" |Format-List > "$d/frozen.txt"
Get-Content "$d/frozen.txt" -First 4
$set=node tools/New-InferenceSet.cjs
if($LASTEXITCODE){exit 2}
$set > "$d/set.txt"
Get-Content -Encoding utf8 $set -First 3
Get-FileHash "$d/run.ps1",$set|Format-List > "$d/input.txt"
$ErrorActionPreference='Stop'
& "$d/run.ps1"
node "$d/analyze.cjs" > "$d/comparison.json";if($LASTEXITCODE){exit 1}
& "$d/run.ps1" -Cases base-8,both-8 -SetKind full
& "$d/run.ps1" -Cases both-8 -SetKind qa
& "$d/run.ps1" -Cases cache-1,depth-1,depth-8,cache-8
& "$d/run.ps1" -Cases both-1,base-1,base-8,both-8 -Repeat
& "$d/run.ps1" -Cases base-2,both-2,both-4,base-4 -Repeat
node "$d/review.cjs" full > "$d/full.json"
node "$d/review.cjs" qa > "$d/quality.json"
node "$d/review.cjs" > "$d/paired.json"
```


## 新题首轮

[完整对照](comparison.json)，表中同一行先列单步基线，再列两项联合。每组 1201 个实际输出，其中 1169 个计入解码。32 个请求 token 序列、长度、停止原因完全相同，30 个达到输出上限。由此只能判断已生成部分是否变化。

| 宽度 | 总解码 t/s | 首字中位秒 | 轮间隔 P95 毫秒 | 峰值工作集 GiB | 触及长度上限 |
| --- | --- | --- | --- | --- | --- |
| 1 | [8.55](base-1.txt) → [10.51](both-1.txt) | 4.77 → 4.45 | 277 → 283 | 13.10 → 13.72 | 7/8 |
| 2 | [13.05](base-2.txt) → [12.01](both-2.txt) | 6.25 → 6.42 | 250 → 425 | 13.20 → 13.90 | 8/8 |
| 4 | [14.00](base-4.txt) → [15.66](both-4.txt) | 8.46 → 7.73 | 463 → 531 | 13.52 → 14.10 | 7/8 |
| 8 | [14.71](base-8.txt) → [13.97](both-8.txt) | 15.52 → 15.46 | 1007 → 1170 | 14.04 → 14.68 | 8/8 |

| 宽度 | 补偿读取次数 | 取用未就绪次数 | 累计等待线程毫秒 | 联合版第 1、2、3、4 步采纳 / 提交 |
| --- | --- | --- | --- | --- |
| 1 | 9405 → 3398 | 3082 → 614 | 1497 → 375 | 68/94，29/43，14/17，2/4 |
| 2 | 8238 → 3403 | 3169 → 695 | 1611 → 573 | 90/116，28/49，12/17，4/5 |
| 4 | 8015 → 3513 | 3524 → 899 | 2912 → 846 | 89/116，32/41，10/14，4/4 |
| 8 | 9668 → 3790 | 5215 → 1159 | 8408 → 2266 | 103/125，28/34，10/18，2/3 |

各档均显著减少了补偿读取和阻塞次数。8 路主模型的基础专家等待却从 6.49 增至 7.19 秒，解码时草稿阶段从 1.15 增至 1.66 秒。补偿等待是累加的线程时间，不能从墙钟直接扣除。首测 2、8 路负收益，按原题复测。


## 八路等长与质量

[0037 等长集](../0037-cpu-waves/full.tsv) 每条 64 token，8 条实际输出 512 个，扣除首字 504 个。[基线](full-base-8.txt) 与 [联合](full-both-8.txt) 运行一次，基线先跑。[对比](full.json)为 13.96 → 14.94 t/s（+7.0%），峰值 14.12 → 14.59 GiB，末路完成从 51.22 降至 48.77 秒。因每轮采纳量不同，各请求并非同时完成。严格取八路同时活跃的轮次为 41 → 32 轮，速度 14.08 → 15.01 t/s，仍未达到 20。补偿读取 11815 → 3746，取用时未就绪 6341 → 973，提案采纳 159/214 → 195/252。联合版仅两次提交第三步，未提交第四步，其余位置留给同时活跃的请求。输出与停止原因相同。

[固定题输入和标准](../0037-cpu-waves/set.cjs)、[八路联合原始输出](qa-both-8.txt)、[逐题复核](quality.json)。复用[0039 的单步及 Q8 对照](../0039-cpu-joint/quality.json)进行内容回归，不跨轮比较速度。全部 32 题与旧单步混合方案逐 token 一致。24 道封闭题按原始答案严格匹配 21/24，ID 20 多句号、29 首字母大写、23 的中位数给出 8 而应为 6。仅看内容为 23/24。和旧全 Q8 输出不同的题号仍为 1、8、9、10、11、13、23、24、29。ID 10 要求一句提醒，混合方案仍给出多个版本且截断。长回答、新题和固定题合计 72 个不同请求没有发现相对单步混合基线新增的差异，不能推断任意长度、采样设置或其他模型均无损。


## 拆开测试

仅单路和八路在同一组输入上补测两个独立开关。各单项一次，表中基线和联合使用首轮记录。前后分时运行，机器波动影响归因，不把各组收益相加。

| 路数 | 仅补偿 t/s | 仅动态链 t/s | 基线 t/s | 联合 t/s | 仅补偿 / 仅动态峰值 GiB |
| --- | --- | --- | --- | --- | --- |
| 1 | [10.10](cache-1.txt) | [11.00](depth-1.txt) | 8.55 | 10.51 | 13.49 / 13.33 |
| 8 | [15.46](cache-8.txt) | [13.87](depth-8.txt) | 14.71 | 13.97 | 14.52 / 14.21 |

只开补偿优化时，单路补偿提交 9405 → 3383，八路 9668 → 3780。取用未就绪次数分别为 3082 → 628、5215 → 1160。只开动态预测链在八路样本中虽然多接受了 27 个候选，但也多验证 40 个候选，轮间隔 P95 从 1007 增至 1233 毫秒，整批未加速。在相同的预测深度设置下，补偿开关没有改变分位置提交数和采纳数。所有单项输出均与同题基线一致。


## 倒序复测与决定

[汇总和各组统计](paired.json)。端点按计划复测，中间档观察到两路首轮下降后也做同题复测。只交换程序顺序。合并解码速度为两轮有效解码输出之和除以两轮解码秒数之和，峰值取两轮最大值。每个宽度所有配置与重复测量均和同题首轮基线逐 token 一致。

| 宽度 | 倒序基线 → 联合 t/s | 两轮总解码 t/s | 增幅 | 每路均值 t/s | 含输入总 t/s | 峰值 GiB | 轮间隔 P95 毫秒 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | [10.25](repeat-base-1.txt) → [10.81](repeat-both-1.txt) | 9.32 → 10.66 | +14.3% | 9.60 → 10.47 | 3.84 → 4.23 | 13.10 → 13.72 | 246 → 272 |
| 2 | [12.02](repeat-base-2.txt) → [12.74](repeat-both-2.txt) | 12.51 → 12.36 | −1.2% | 7.99 → 7.84 | 6.38 → 6.33 | 13.20 → 13.90 | 291 → 410 |
| 4 | [14.57](repeat-base-4.txt) → [13.39](repeat-both-4.txt) | 14.28 → 14.43 | +1.1% | 4.72 → 4.80 | 7.72 → 8.10 | 13.52 → 14.10 | 480 → 629 |
| 8 | [13.80](repeat-base-8.txt) → [14.80](repeat-both-8.txt) | 14.24 → 14.37 | +0.9% | 2.26 → 2.32 | 8.48 → 8.60 | 14.04 → 14.68 | 1029 → 1135 |

单路两轮均有提升，但基线波动大，合并仍差 1.34 t/s 才达到 12。八路混合相距 20 还有 5.63 t/s。2、4、8 路均出现一轮下降、一轮提升，不能据此确认稳定提速。八路两轮补偿提交 19336 → 7580，取用未就绪 10475 → 2304。保留两个主引擎显式开关，默认仍为随基础权重淘汰、单步验证。下一步优先检验八路只保留补偿缓存，按实测验证成本限制可追加位置，分开测草稿算分时间、全词表验证和专家等待，兼顾批次间隔。没有把单轮最快值或拒绝的候选算入达标结果。

## 回归命令

[无默认特性](no-default.txt)、[全部宿主目标](all-targets.txt)、[相关子集](portable.txt)、[原生相关子集](native.txt)、[Node](node.txt)。

```powershell
$man='aios-inference/Cargo.toml'
$env:RUSTFLAGS=$null
cargo test --manifest-path $man --offline --no-default-features *> "$d/no-default.txt";Get-Content "$d/no-default.txt"|Select-String 'test result:|error'
cargo test --manifest-path $man --all-targets --offline --features host -- --test-threads=1 *> "$d/all-targets.txt"; Get-Content "$d/all-targets.txt" | Select-String "failed;|^error" |Select-Object -First 5
cargo test --manifest-path $man --offline --features host --lib -- host::scheduler host::q8 host::qwen4 host::guide host::generic host::adaptive host::reuse --test-threads=1 *> "$d/portable.txt"; Get-Content "$d/portable.txt" -Tail 6
node --test tools/experiments.test.cjs tools/qwen4-summary.test.cjs *> "$d/node.txt";Get-Content "$d/node.txt" -Tail 10
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --manifest-path $man --offline --release --features host --lib -- host::scheduler host::q8 host::qwen4 host::guide host::generic host::adaptive host::reuse --test-threads=1 *> "$d/native.txt";Get-Content "$d/native.txt" -Tail 6
git -c core.safecrlf=false diff --check;rustfmt +stable-x86_64-pc-windows-gnu --edition 2024 --check aios-inference/src/host/qwen4/mod.rs
node tools/experiments.cjs --check
```


无默认特性 34 通过。宿主机所有目标 91 个库测试、5 个示例测试通过，30 个依原标记忽略。相关子集普通和 native 各 35 通过、6 忽略。Node 13 通过，无失败。[审计程序与结果摘要](audit-hashes.txt)。
