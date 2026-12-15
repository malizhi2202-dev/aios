# AIOS 测试、落地与故障闭环

项目：D:\ai\aios｜适用范围：持续执行 AIOS-MILESTONES.md 中已经约定的完整路线。  
本文件是验收规范与已有证据索引。它不等于所有项目功能已经完成，也不声称已经穷举所有测试。结论要绑定版本、镜像哈希、测试配置和实际日志。

## 里程碑全量回归

每次里程碑交付前必须用候选版本跑完工作台的固定 1,500 项。三批各用干净的 VMware 测试盘，包含 1,000 道系统问答、200 个操作场景（1,260 步）和 300 道通用问答。合计检查 2,560 条输入记录。局部复现只用于定位。每次修复后重新构建候选版，用新批次名完整重跑三批，不拼接不同版本的结果。

- [复跑说明](desktop-c/tests/dialog_suite/README.md)列出构建、输入和复核方法。保留各批的启动盘哈希、串口日志、输入清单、评分依据及逐题结果。对照上一个里程碑，确认每个题号、输入、上下文和操作步骤一致。新题另加，不得覆盖或削减原题集。
- 在 desktop-c 目录运行 `node tests/dialog_suite/milestone.cjs 上一版.json 候选版.json`。缺测、未复核、重复使用旧批次、操作断言变化或任何一道从通过转未通过都应返回非零。汇总新增失败、已修复、尚未通过的题号，检查模型错答、格式、意外操作、输出中断和设备数据缺失。
- 不得以总通过数上涨抵消退步。保留原失败证据，再定位、修复并完整复测。无新增失败只说明通过了这项回归检查。仍然失败的用例继续单列，不能据此将其他验收项标为通过。

每个里程碑还需分别复测已纳入的扩展集，按各自的固定编号对照上版。用 `node tests/dialog_suite/all-sets.cjs 上版清单.json 本版清单.json` 核对固定集和所有扩展集。清单格式见[复跑说明](desktop-c/tests/dialog_suite/README.md#防止回归和过拟合)。每个里程碑另用 `node tests/dialog_suite/generate-operations.cjs random 100` 生成一批新随机操作题，保存随机种子和冻结文件。以前每轮的随机题都要原样复跑。新扩展题在候选版代码固定后编写，先锁定期望并去重，再首次测试、独立计分。已用于调试的题目归入常规回归，不再作为未见题。避免用新增容易题改变原始 1,500 项的分母。

## 1. 每一阶段必须落盘的东西

每阶段新目录保留四类材料，不覆盖已验收的旧阶段：

1. 实现说明：对应里程碑编号、入口和模块改动、接口约定、已知限制、构建/部署/回退步骤。
2. 测试矩阵：编号、对应需求、输入与前置条件、预期、环境、命令、输出日志、结果。状态只用 PASS、FAIL、NOT RUN、N/A；N/A 说明理由，NOT RUN 写明缺的依赖或环境。
3. 原始证据：工具与平台版本、镜像及必要输入的 SHA-256、起止时间、退出码、宿主测试、各来宾串口日志。不同产品或配置分别标记，不用 QEMU 的结果代替 VMware。
4. 故障记录：第一次失败的复现方法和原始输出、排查证据、修复范围、原用例和相关回归的复测输出。不能把失败靠改变断言或删除用例抹掉。修复完成但没有复跑，仍记 NOT RUN。

交付顺序：需求与测试 → 建立能失败的验证 → 实现 → 构建并校验镜像 → QEMU → Windows VMware → 定位和修复 → 重跑原始失败与全部相关回归 → 更新文档。仅在本阶段的必做门槛均有实际证据且没有未解释的 FAIL 后宣布通过；不能拿局部通过代替整套系统完成。

## 2. 覆盖和验证原则

- 正向：真实入口、预期产物、返回值和状态迁移。跨应用用例不能只跑 mock。
- 负向：未授权、格式不合法、错误参数、版本不符、超配额、校验失败。失败要可诊断且不能扩大影响。
- 边界：空、最小、最大、零长度、跨页、截断、对齐、整数溢出，按数据和接口的真实约束取值。
- 故障与恢复：进程异常、超时、断电/重启、缓存耗尽、文件冲突、磁盘写入中断和结果不确定。外部副作用不得在回执未知时自动重试。
- 并发与隔离：多任务共享硬件、独立地址空间/浏览会话/同名文件、暂停一个不阻塞另一个；负载下还要测资源公平和可取消性。
- 回归：每次更改内核均复查 M0 引导与 M1 的相关保护测试。运行至少一组真实启动及故障用例，不只用构建成功或单元测试背书。
- 环境：QEMU 用于快跑及多组合；已经列为交付目标的 Windows VMware 要在实际宿主上运行。未经授权不改物理磁盘、宿主引导或安全配置，不干预用户已有虚拟机。

## 3. 已有可复核证据

| 用例/需求 | 结果 | 证据 |
| --- | --- | --- |
| M0-BOOT：UEFI 退出、物理帧分配及来宾读写 | PASS | M0\dist\verification.log；5 个宿主用例，3 组 QEMU |
| M0-VM-ISO：VMware ISO 启动及独立回归 | PASS | M0\dist\vmware-serial.log，及 M0\dist 下 vmware-test-* |
| M0-VM-DISK：不挂 ISO，独立 GPT/FAT32 VMDK 冷启动两次 | PASS | M0\dist\vmware-disk\cold-boot-1.serial.log、vmware-serial.log |
| M1-CPU：两个 CR3、两个 CPL=3 任务、APIC 两次抢占 | PASS | M1\dist\verification.log 及 M1\dist\vmware-test-c67d10c0841b\vmware-serial.log |
| M1-PROT：I/O、代码段写入、NX 数据页执行、越权读内核均拒绝 | PASS | M1 VMware 串口四组拒绝标记；越权读之后另一个进程继续 |
| M1-IPC：允许的消息送达，反向未授权请求拒绝 | PASS | M1 VMware 来宾；队满、FIFO和接收端关闭也通过宿主测试，尚未做变长 IPC 的来宾验收 |
| M1.5 有界 IPC 服务 | PASS (fixed transport scope) | 独立无分配服务：8 端点/8 活动身份/4 深队列/256 字节，按内核任务和工作区授权，句柄代数防复用。宿主离线锁定测试 271/271；专用 QEMU 和 VMware 来宾验证 0/1/256/257 字节、FIFO/满空队列、未授权和坏指针、短缓冲区不出队、退出/故障清理及重建后旧句柄拒绝。两者启动盘不变，服务盘 changed LBAs `[]`；VMware 原有两台 VM 列表恢复。详见 M15-IPC-SERVICE/dist/M15-ACCEPTANCE.md。R1/R2、真实 ASR 仍 NOT RUN；带审批工作流的故障分支未单独注入测试。 |
| M1-DYNAMIC：通用进程装载、长期回收、SMP、SIMD 切换 | NOT RUN | 不在这份双进程验收镜像范围，不能据此说通用进程系统已完成 |
| M3.1-TASK-WORKSPACES | PASS | 两个 ring3 任务共享已安装 alpha provider；workspace/cookie fixture 返回隔离网页数据，CSV/Markdown 同名文件和会话隔离通过。129 个宿主用例、UEFI check/release、Windows VMware 来宾通过；两次陷入栈峰值 36,104/65,536 字节，4 KiB guard 完好。汇总 M31-TASK-WORKSPACES/dist/M3.1-ACCEPTANCE.md。真实网络 peer、QEMU NOT RUN。 |
| M3.2-AR-6-VMWARE-GUEST | PASS | Six fresh VMware phases passed with file-backed disks only. Receipt replay adapter=1; Unknown no-retry adapter=0; allowed service LBAs only; boot VMDKs unchanged; three-entry baseline inventory restored. Report/manifest/run hashes are recorded in AIOS-CHECKPOINT.md and M32-APPROVAL-RECOVERY/dist/AR-6-VMWARE-GUEST-ACCEPTANCE.md. Real power loss, external side effects, production grants and network NOT RUN. |
| M3.2-APPROVAL-RECOVERY overall | PASS | All six sub-items and integrated M3.2 acceptance passed. Report, manifest and aggregate verification hashes are recorded in AIOS-CHECKPOINT.md and M32-APPROVAL-RECOVERY/dist/M3.2-ACCEPTANCE.md. Real power loss and real external actions remain NOT RUN. Next M3.3. |
| M3.3-NATIVE-WORKBENCH | IN PROGRESS | Host and deterministic QEMU voice/Shell paths passed. Corrected VMware boot-flat SHA-256 336E4E2651956744407F9AF47D910F9D6BDC4F1D48960CFED866F46965127882 recorded nonzero microphone PCM; current-image manual native Shell task/result, explicit approval, graphical task/result and pending-task cancellation passed. Cancellation service writes were limited to authorized approval LBAs 2542,2543,2546,2547. Evidence and hashes are in AIOS-CHECKPOINT.md and the four M33-VMWARE-* reports dated 2026-12-03; four-gate status in M33-NATIVE-WORKBENCH/dist/M33-ACCEPTANCE-PENDING.md. Active microphone source removal/recovery remains DEFERRED at user request; real open-vocabulary ASR and full natural-speech execution are NOT RUN and depend on R2. No whole-M3.3 pass claim. |
| R0 CPU reference backend | PASS (fixed fixture scope) | Pure Rust ring-3 one-layer Transformer, bounded model/tokenizer loader and typed model-handle API; host 264/264; QEMU and isolated VMware passed 14 guest negatives, all 48 reference logits, three exact token IDs. Separate QEMU/VMware FPU context-isolation passed. Identical QEMU/VMware inference boot-flat SHA-256 33F42730BA45B9E3B4DFD78CDEF82A2ABD736AD0F3266B9D6AE12E04AEF65F74; service disk changed LBAs [] in final inference runs. Full evidence, failures, source hashes and boundaries: R0-CPU-REFERENCE/dist/R0-ACCEPTANCE.md. R0 is not ASR or a general model adapter. |
| R1/R2, M4.x and cross-architecture | R1 IN PROGRESS; R2/M4.x NOT RUN | R1 Rust guest fixed-model functional matrix passed 21/21 in QEMU and isolated VMware on current source; two-client synthetic finite-weight overflow/Error-terminal probe also passed both fresh guests, with forged status rejected; four current-source interference groups passed 30/30 measured pairs each. Latest-source three mixed-four repetitions met throughput; short first-token ratios were 1.466x (one anomalous solo p95 sample), 8.246x and 9.409x, so the original <=2x gate is not reliably met. R1 overall OPEN. User explicitly retained the original R1→R2 dependency and unchanged <=2x gate on 2026-12-04; the later dependency split proposal was declined. R2 real models/ASR, M4.x and cross-architecture retain their own gates. M3.3 integrated voice stays IN PROGRESS; microphone removal/recovery stays DEFERRED. |
| R1 shared-page data path, 2026-12-04 | Functional PASS; original performance FAIL | Four prefill/decode × cold/prewarm groups each passed 30/30 measured pairs in fresh QEMU and isolated VMware. Current-source 1/2/4/8-client normal flows and mixed-four functional checks passed. One matched, uninstrumented VMware run measured R1/full-R0 throughput 2.7178x (>=1.5x) but mixed short first-token p95 55,195 ns versus same-source solo 2,845 ns (19.4007x, >2x). Later buffered scheduler tracing found 5 or 10 dispatches before most short ticks and some service-side publication holds; the combined short-window/first-token-flush candidate still measured 20.9395x and was rejected. Candidate source was restored to exact pre-candidate hashes; full host suite and fresh QEMU/isolated VMware n2 smoke passed after restoration. Instrumented traces are diagnostic only, not release measurements. Subsequent bounded-service-burst (4.10898x) and first-token-kernel-lease (12.3082x) candidates also failed the unchanged latency gate, were exact-restored, and passed normal host plus fresh QEMU/isolated VMware n2 smoke after revert. A read-only arrival audit of the rejected lease run found most short arrivals separated by 11-14 us while first-token latencies remained about 10-25 us; it does not prove lease activation. Reports, raw logs, hashes, and boundaries are indexed in AIOS-CHECKPOINT.md. R1 OPEN, R2 NOT RUN; original dependency and performance gates remain. |
| R1 short-frame lease candidate, 2026-12-04 | Pair and shared functional PASS; latency reliability FAIL; full R1 OPEN | Kernel grants the feature-gated short lease only for a valid short request at the live shared-page head; a read-only peek leaves the frame queued. Host 60 groups/0 fail; fresh QEMU and isolated one-vCPU VMware shared matrices each 20/20 applicable cases PASS. Four prefill/decode × cold/prewarm groups each passed 30/30 pairs and a single same-source solo-relative short/long bound check. Five subsequent matched solo/mixed-four/full-R0 VMware repetitions had short first-token ratios 0.107/1.311/1.102/56.120/1.361x versus the unchanged ≤2x gate; one 94,450 ns mixed short request caused the fourth-run failure. Full-R0 throughput was 2.184/1.889/2.161/1.698/2.092x, all ≥1.5x. The very slow first-run solo baseline is retained, and the fourth-run failure is not excluded. Shared saturated-reply cancellation, in-flight lease invalidation and final memory/fault audit remain pending. Raw evidence and hashes: AIOS-CHECKPOINT.md rows R1-SHORT-FRAME-ELIGIBILITY-PAIR-20261204, R1-SHORT-FRAME-ELIGIBILITY-SHARED-MATRIX-20261204 and R1-SHORT-FRAME-ELIGIBILITY-MATCHED-FAIL-20261204. R1 OPEN, R2 NOT RUN. |

2026-12-03 scope note: the user deferred M3.3 running sound-card disconnect/reconnect. It remains DEFERRED/NOT RUN. Corrected-image VMware desktop and native Shell tasks, approval and cancellation have since passed; integrated M3.3 remains IN PROGRESS because the hardware negative gate and real ASR chain are incomplete.

M1 构建/复测命令（在 M1 目录运行）：Linux 侧 Rust 1.85.1、目标 x86_64-unknown-uefi；依次执行 cargo test --locked、bash scripts/build-iso.sh、python3 scripts/test-qemu.py 及在 dist 下运行 sha256sum -c SHA256SUMS。QEMU 10.0.13/OVMF 分别测试 q35/64 MiB、q35/256 MiB、pc/128 MiB。Windows VMware Workstation 17.6.2，执行 pwsh -File .\scripts\test-vmware.ps1，脚本只创建并关闭自己的测试来宾。部署前后的镜像 SHA-256 为 a843a6a06cc97d6a9cba02e7462ac6f4b7d5b0a786cc3cc909ea77b09f02e1da。

M1 闭环实例：首次接管 CR3 时 QEMU 执行取指触发页错误，随后双重/三重故障；改用显式 volatile 访问写入裸物理页及页表后，重跑最初的 q35/64 MiB 及其他两组 QEMU，随后在 Windows VMware 复测。正式通过日志已落盘；首次失败完整调试日志原本在云构建环境，不在此次 Windows 交付包，不能计作完整落盘证据。今后将原失败日志和复测日志一起归档。

## 4. 紧接着要做的 M2.1 验收矩阵

| 用例 | 判据 |
| --- | --- |
| ELF-01 正向 | 从独立编译的 ELF64 装入用户地址空间，CR3 隔离下从入口执行，正确返回或退出 |
| ELF-02 文件格式 | 拒绝错误 magic/位宽/字节序/ISA/类型、截断的表头或 program header |
| ELF-03 内存边界 | 拒绝 offset + size、vaddr + memsz 溢出；拒绝越过用户窗口或 file size > memory size；验证 BSS 零填充 |
| ELF-04 权限布局 | 拒绝 W+X、无有效执行入口、重叠页及与保留区域冲突；核对代码/数据页权限 |
| ELF-05 故障隔离 | 坏文件或异常终止不影响另一任务；状态及错误可定位。动态回收如未实现必须单独列为 NOT RUN |
| ELF-06 回归 | 保持 M0/M1 引导、定时抢占、页保护和 IPC 的既有证据；QEMU 与 VMware 分开记录 |

流程同样适用于后续 SDK、任务隔离和自研推理。推理基准要独立记录精度、吞吐、首 token 和逐 token 尾延迟、峰值内存，以及长短混合请求的取消与公平性，按专项里程碑验收。

## 5. R1 推理专项：长短请求互扰（固定模型当前源码四组已运行；R1 整体未验收）

本节是测试设计，不是性能结果。固定机器与来宾资源、模型和分词器版本、权重散列与量化、输入长度、生成上限和采样参数；记录种子与工具版本。先跑短请求独跑及长请求独跑基线，再用相同的短请求与长请求跑以下两个用例。每次单独运行，不能把两个短请求塞在同一轮。

| 用例 | 触发与验收 |
| --- | --- |
| R1-CONT-PREFILL | 通过服务端事件，在长请求已开始处理输入且尚未发出首 token 时注入短请求；串流日志必须证实短请求已在该区间进入队列。若未落在区间，记录为无效运行而不是 PASS。 |
| R1-CONT-DECODE | 在长请求发出首 token、但仍在解码时注入同一短请求；日志必须证实两请求在解码期重叠。 |
| R1-CONT-CACHE | 两个场景均分缓存重置和同信任域共享前缀预热两组；模型常驻状态保持一致，验证命中情况并分组报告。对不同信任域重复相同前缀，必须无跨域私有缓存命中。 |

保留请求级原始记录：运行编号、信任域和缓存组、请求到达/入队/首 token/完成的时间戳、长流各 token 的时间、缓存命中情况、取消或失败原因。分别报告短请求客户端 p95 首 token 延迟、长流 p95 与最大 token 间隔、峰值内存、失败或取消数，以及双方都满足各自延迟门槛的请求对每秒完成数。短请求用里程碑的同版本单请求 p95 倍数门槛；长流间隔上限依独跑基线，在运行优化版本前定稿。重复轮数、有效样本数和计算口径随结果公布，少量样本不作稳定 p95 的依据。取消及过载另测，语音转写和应用执行的端到端延迟另记，不混入引擎基准。任何失败保存原始记录，修复后重跑同种子/同条件及相关回归。

## 6. M2.1 实际验收

启动阶段的静态 ELF64 装载：13 个宿主用例、3 组 QEMU 和独立 Windows VMware 来宾通过。证据：M21\AIOS-M21-验收.md；M21\dist\vmware-test-de966c333303\vmware-serial.log。tdd-red.log 保留首次预期失败；host-tests.log、qemu-tests.log 为复测。运行期从文件系统装载、动态链接、内存不足时回滚、长时回收和 ARM64 仍为 NOT RUN。

## 7. AIOS-RESUME-FIXTURE：断点恢复判定

实测 PASS（6 条断言，Windows PowerShell）。只在实际断点文档副本上模拟：产物和日志齐全但未回写通过，先核对；标了通过但构建或日志散列失配，重跑该细项；只有状态和证据均匹配才进入下项；原断点未改动。脚本与复测日志分别在 checkpoint-validation/test-checkpoint-resume.ps1 和 checkpoint-validation/checkpoint-resume.log。复现：在项目目录运行对应脚本。

此项仅验证恢复判定，不覆盖真实构建进程被杀、掉电、后台唤醒或操作系统进程回收。M2.1-LIFE 的实际验收状态不变，不创建定时任务。

| R1 timer-lease current source, 2026-12-05 | Functional PASS; numeric reliability FAIL; R1 OPEN | Host feature-on tests and feature-off UEFI build passed. Shared QEMU/isolated VMware matrices 20/20 each, plus saturated shared-reply cancellation negative both guests after fixing target-only fixture assertion. One five-round matched VMware set had short latency ratios 1.363/1.399/1.084/1.404/1.480 (all <=2) and throughput 2.358/1.710/1.891/1.925/1.313 (last <1.5 FAIL); fresh new-image replication passed all five: latency 1.356/1.250/1.132/1.243/1.262, throughput 2.262/1.751/1.830/1.945/2.098. Earlier 56.120x latency failure remains historical. In-flight lease exit negative and final memory/fault audit NOT RUN. R1 OPEN, R2 NOT RUN; original dependency and thresholds unchanged. |

| R1 lease-retirement current source, 2026-12-05 | Functional PASS; interference latency FAIL; R1 OPEN | TDD in-flight short-lease exit negative failed before fix and passed after explicit identity invalidation in QEMU and isolated VMware; peer client completed and IPC cleaned. Current-source host 60 groups/0 failures, feature-off UEFI build PASS, shared QEMU and VMware matrices 20/20 each. Current-source five-round matched VMware latency ratios 1.180/1.287/1.221/1.312/1.277 <=2 and throughput 2.023/1.533/1.853/1.744/2.279 >=1.5. However event-triggered prefill/decode cold/prewarm groups under a predeclared 13,970,950-cycle short bound failed 2/4 in first run and 2/4 in fresh repeat, with different failing groups; each group retained 30 valid overlapping pairs and long decode gaps passed. Root cause remains under diagnosis. Earlier throughput 1.313 failure retained. R1 OPEN; R2 NOT RUN. |

| R1 VMware interference diagnosis and limit audit, 2026-12-05 | Limit/fault PASS; interference gate FAIL; R1 OPEN | Feature-gated timing traces show a 15,240,300-cycle short first-token sample: claim after 1,800 cycles, service hint after 2,949,700, handoff after 108,500, preferred client selected after 300, CR3 switch marker after 3,035,900, then 9,143,425 cycles until client resumes and 675 cycles to token0. This localizes the extra delay after CR3 switch, without proving host descheduling versus guest interrupt timing. VMware 17.6.2 log reports Hyper-V detected and ULM monitor mode; guest PCID masked. Five mixed-four runs each reported 557,056-byte task peak, 1,088-byte logical KV peak <=4,096 and zero failures/leaks. Pressure, faults, cancellations and slot reuse passed current-source isolated VMware matrix. Parser 9/9, Rust host 60 groups/0 failures, feature-off UEFI build PASS. Predeclared interference p95 failed 2/4 groups in each of two unchanged-source VMware runs; R1 OPEN, R2 NOT RUN. |

| R1 bounded reply delivery lease, 2026-12-05 | Measured gates PASS; whole-branch review PENDING; R1 OPEN | APIC timer trace identified preemption after reply handoff and before client resume; bounded identity/workspace/generation delivery priority fixed it. TDD focused 6/6, full Rust host all-targets, feature-off UEFI and M15/R0/M33 host regressions PASS. Two independent event-triggered four-group QEMU/VMware runs have 30 valid/qualifying pairs per group and all predeclared short/long p95 bounds PASS. Five matched VMware repetitions pass latency <=2x and throughput >=1.5x. Fresh current-source shared matrices QEMU/VMware 20/20 each; saturated reply cancel and in-flight lease exit negatives PASS both; 1/2/4/8 full-R0 vs R1 benchmark has eight QEMU and eight VMware guests, five warmed trials/client and 150 audited rows. Fixed small model only; 4/8 homogeneous tail values are retained. Dedicated service disks unchanged across 30 audited VMware logs; original two VMs untouched. Whole-branch reviewer is still examining the complete implementation. See R1-CONCURRENT-INFERENCE/dist/R1-ACCEPTANCE.md and newest checkpoint rows. R2 NOT RUN. |
