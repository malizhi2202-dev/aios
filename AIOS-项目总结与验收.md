# AIOS 项目总结与实施基线

更新日期：2026-11-28  
工程目录：D:\ai\aios  
本文把语音讨论中的目标、技术决定、验收方法和已经验证的结果汇总到一起。后续工作以目录内源码、镜像散列和真实来宾日志为准。

## 1. 要做什么

AIOS 是从底层重新编写的独立操作系统，内核用 Rust，不修改 Linux，不做成 Windows 桌面软件、Codex 插件或截图代理。这里的「跨平台」首先指跨 CPU 架构：先验收 x86_64，再移植 aarch64；手机还需要独立适配启动链、设备和权限，不能只靠重编译。Windows 作为测试宿主，通过已有 VMware 运行 AIOS 来宾，不接管宿主引导，不写宿主物理磁盘。

用户用中文或英文输入文字，也可以说话，下达的单位是一个「任务」而非一次点击。一个任务可同时调用浏览器、表格、文档、文件、网络和模型；项目 A 和项目 B 也可同时调用同一种软件，但各自使用自己的实例或会话。用户继续操作前台，需要时从工作台展开某个任务的输出或独立桌面，不查看时也不影响后台执行。系统不得通过截取全局桌面、识别画面或抢鼠标来区分这些任务。

## 2. 怎样实现

| 层 | 职责 | 边界 |
| --- | --- | --- |
| 架构与启动 | UEFI 引导、中断、定时器、MMU、上下文切换 | CPU 差异放在架构层，不泄漏到应用 SDK |
| Rust 内核 | 物理页、虚拟地址空间、线程调度、受权限约束的 IPC | 不把 LLM、屏幕识别或任意进程读取放进内核 |
| 用户态系统服务 | 安装登记、能力注册、任务工作区、文件视图、资源配额与审计 | 一个工作区可包含多个进程；权限按任务发放，不自动继承宿主的文件或账户 |
| 应用 SDK | 统一声明功能的输入、输出、版本、权限和副作用；生成调用入口 | 新应用装好即可登记能力；MCP 是可选桥接，不是系统调用 ABI |
| 工作台和模型 | 自然语言/语音输入、计划执行、审批、日志、产物与恢复 | 模型提出动作，确定性策略核查权限；查看任务不是控制任务的鼠标 |

指令集和机器码是执行基础，但不会直接标记「插入表格」这类业务意图。设备驱动、进程切换和权限隔离在底层兑现，应用功能由统一 SDK 注册成可调用语义。对闭源、未注册且没有开放格式或协议的软件，不承诺原生兼容，也不以读取它的私有内存或切到前台截屏为默认退路。

参考边界：seL4 可借鉴微内核与权限思路；Apple App Intents 可借鉴应用动作声明；AGI Research 的同名 AIOS 可参考 Agent 运行时。三者不是本项目实现，也不替代从零写内核。

## 3. 从场景倒推验收

- **任务互不串用：** A、B 两个任务都能调用网页、表格和文档能力，同时各自写入同名输出；文件、浏览器会话和日志不串。前台键鼠保持用户控制。
- **一个任务暂停不拖住其他任务：** A 遇到登录、授权或共享文件版本冲突，记录暂停原因；B 正常完成。A 恢复时不从零重跑已确认的步骤。
- **权限不以「模型说可以」为准：** 尝试跨工作区读取或发送未经授权的 IPC，必须被拒绝且仅影响相关进程。外部动作需授权，崩溃恢复先核查回执，不在结果不明时自动重发。
- **安装即扩展：** 新应用用 SDK 打包并注册能力；工作台无需改代码即可发现新动作。错误参数、版本不兼容和未授权调用须可复现地拒绝。
- **资源可控：** 多项目并发时为 CPU、内存、文件、网络和模型设配额。至少覆盖排队、取消、超时、进程崩溃和恢复。
- **可观察且可复测：** 每次改动保留构建信息、镜像散列和各虚拟机的串口日志。按「构建 → 打包 → 配置新来宾 → 启动 → 断言日志 → 失败定位 → 复测」执行。QEMU 与 VMware 分开验收。

## 4. 里程碑

| 阶段 | 验收门槛 | 当前状态 |
| --- | --- | --- |
| M0：引导 | x86_64 UEFI 直接启动 AIOS，退出 Boot Services；分别写入两个物理页并读回，串口输出 PASS | ISO 路径已通过 QEMU 与 Windows VMware |
| M0 磁盘补验 | 仅用 AIOS 虚拟磁盘冷启动，拆除 ISO 后仍可再启动 | 待验证；不能把 ISO 启动算成磁盘安装 |
| M1：内核机制 | 独立页表、异常处理、ring 3 用户态、两个任务经时钟调度；越权内存或 IPC 不影响另一个任务 | 未验收 |
| M2：应用生态 | 原生 SDK、安装注册、工作区资源隔离。两个多应用任务端到端并发，含一组拒绝测试 | 未验收 |
| M3：用户体验 | 中英文文本和语音、任务进度、产物、审批、故障恢复和去重 | 未验收 |
| M4：发行与跨架构 | 可复建镜像与虚拟磁盘安装；x86_64 回归后移植 aarch64，每个目标单独测试 | 未验收 |

## 5. 当前实际成果

- D:\ai\aios\ROADMAP.md：原始路线图，保留。
- D:\ai\aios\AIOS-M0.zip：已经写到 D 盘并读回校验的原始交付包。SHA-256：22d2a4800322cce4b12d4eaacf800bf8890ed87a719641f5c236571b2d3d4ec9。
- D:\ai\aios\M0\src：Rust 代码。M0 包括 UEFI 到内核的交接、内存图读取、引导期页分配和串口；尚未实现用户进程隔离或抢占式调度。
- D:\ai\aios\M0\dist\aios-x86_64.iso：镜像。SHA-256：6de7a0a4d381b7074d9fef8e89d684f9a71a5e368a6b60ac5dcef7eddc2707ee。
- D:\ai\aios\M0\dist\verification.log：5 项内存分配测试通过；QEMU/OVMF 分别在 q35/64 MiB、q35/256 MiB 和 pc/128 MiB 完成来宾自测。
- D:\ai\aios\M0\dist\vmware-serial.log：Windows VMware Workstation 17.6.2 实测日志。顺序出现 AIOS EFI ENTRY、AIOS EXIT_BOOT_SERVICES OK、AIOS FRAMES OK、AIOS SELFTEST PASS。
- D:\ai\aios\M0\scripts\test-vmware.ps1：本机 VMware 自动复测脚本。它启动独立测试来宾、检查串口标记，并关闭该测试来宾，不关闭用户的其他虚拟机。首次复测已通过。该脚本后加在本机，不在原始 ZIP 中。

本机 Ollama 清单确认存在 gemma4:12b，以及 frozenlab/qwen3-asr 的 1.7b、0.6b 两个版本。Gemma 是本地权重，不是 Gemini 云模型。后续可用 ASR 做语音转写、Gemma 做意图理解，但还没有接入 AIOS、没有运行推理，不是启动或隔离验收的前置项。

后续专项里程碑已明确采用 AIOS 来宾用户态自研 Rust 推理引擎：R0 固定小模型参考后端已验收，R1 固定模型并发功能已实测但原四客户端延迟发布门槛仍失败，R2 真实模型和语音尚未验收。上段 Ollama 清单仅是早期宿主机权重盘点；Ollama 不作为 AIOS 来宾推理运行时。vLLM、SGLang 也只供调度与缓存设计参考。实际模型权重还须逐项核对架构、分词、格式与授权，不能因本机已安装就认定可在 AIOS 使用。最新状态与证据以 `AIOS-MILESTONES.md` 和 `AIOS-CHECKPOINT.md` 为准。

## 6. 接下来做什么

先完成 VMware 虚拟硬盘冷启动补验。内核下一步实现独立页表和异常处理，再接 ring 3、时钟调度与受限 IPC；没有来宾里的正反用例，不宣布隔离可用。应用阶段再用一条包含浏览器数据、文档和表格的任务链验收 SDK 和工作区，而不是只演示单应用点击。

参考资料：
- UEFI Boot Services：https://uefi.org/specs/UEFI/2.10/07_Services_Boot_Services.html
- Rust UEFI 目标：https://doc.rust-lang.org/stable/rustc/platform-support/unknown-uefi.html
- seL4：https://sel4.systems/About/
- Apple App Intents：https://developer.apple.com/documentation/appintents
- AGI Research AIOS：https://github.com/agiresearch/AIOS

## 7. 后续追加：VMware 虚拟硬盘验收已通过

已用 M0 的已校验 EFI 程序构建一块独立的 64 MiB GPT/FAT32 VMware 虚拟磁盘。新来宾只挂这块 VMDK，没有挂载 ISO，也没有网络适配器或物理磁盘直通。两次断电后冷启动均在 VMware Workstation 17.6.2 输出 AIOS SELFTEST PASS。上面表格里的「待验证」是初稿时的状态，此处记录实际通过结果。

- 生成器：D:\ai\aios\M0\scripts\build-vmware-disk.cjs
- 磁盘版来宾：D:\ai\aios\M0\dist\vmware-disk\AIOS-M0-Disk.vmx
- 第一轮日志：D:\ai\aios\M0\dist\vmware-disk\cold-boot-1.serial.log
- 第二轮日志：D:\ai\aios\M0\dist\vmware-disk\vmware-serial.log

目前是预装虚拟磁盘，不是通用交互式安装器。M1 用户态、进程隔离、调度和 IPC 仍需单独验收。
