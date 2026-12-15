# AIOS v34–v44 · 纯 CPU 引擎演进与裸机 AIOS 深度接入

2026-12-14 ～ 2026-12-15 · Windows 主机 & VMware Workstation（Ryzen 9 8945HX · SMP8 AVX2+FMA / AVX-512 VNNI 分级 · Qwen3-4B Q4_K_M · FP16 KV）

[引擎源码](../aios-inference/src/) · [桌面与内核源码](../desktop-c/) · [上一版文档 v33](AIOS-Qwen-v33.md) · [断点状态](../AIOS-CHECKPOINT.md)

[后续优化评审与数学验证](AIOS-Qwen-optimization-review.md) · 26 项候选方案、混合精度、容量约束与验证方法，供后续讨论。

本档承接 [AIOS-Qwen-v33.md](AIOS-Qwen-v33.md)，汇总 **v34 ～ v44** 两个阶段的真实落地内容、实测数据与明确验证边界：
1. **宿主机 `aios-inference` 推理引擎（v34–v43）**：16-row AVX-512 VNNI / AVX2 权重重排、11 种混合精度、长上下文 KV Cache、多模型格式（GGUF / Safetensors / ONNX / AIOS-FMT）、MoE 通用引擎与多芯片架构后端。
2. **裸机 AIOS 操作系统接入（v44）**：将 SMP 多核并行、AVX2+FMA / AVX-512 VNNI 运行时分级、FP16 KV Cache、AIOS Agent Harness（语义结构化拆解 + 按需懒加载 + 严格 128B 断句搬运）、`AIOS-CAP/v1` 开放能力协议、脏扫描线差分刷新与多应用分屏桌面完整接入 `desktop-c` 并生成 VMware 镜像。

---

## 一、推理引擎演进与 Windows 主机纯 CPU 实测（`aios-inference`，v34–v44）

### 1. 同题复测对比（Windows 主机 · Ryzen 9 8945HX · Qwen3-4B Q4_K_M · GPU=0）

与 [v33 文档](AIOS-Qwen-v33.md) 完全同题（`prompt=0`：“为什么白天的天空是蓝色的？”，输入 16 token，输出 64 token，预热 8 token 后正式跑 3 轮取中位数，原生日志见 [cpu-final44.log](../logs/qwen-service/cpu-final44.log)）：

| 版本与投影线程数 | 首字（秒） | 总用时（秒） | 首字后 token/s | 全程 token/s | 前向次数 | 无损推测采纳 | 相比 v32（1 线程） | 相比 v33（12 线程） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [v32 · 1](../logs/qwen-service/cpu-baseline32-rerun.log) | 2.744 | 16.614 | 4.530 | 3.852 | 65 | 0 | 1.00× | — |
| [v33 · 12（默认）](../logs/qwen-service/cpu-final33.log) | 0.342 | 5.188 | 13.003 | 12.337 | 65 | 0 | 3.20× | 1.00× |
| [v33 · 16](../logs/qwen-service/cpu-16-final33.log) | 0.316 | 5.130 | 13.095 | 12.476 | 65 | 0 | 3.24× | 1.01× |
| **[v44 · 12（默认）](../logs/qwen-service/cpu-final44.log)** | **0.102** | **3.123** | **20.868** | **20.491** | **48** | **16** | **5.32×**（首字降 **96.3%**） | **1.66×**（首字降 **70.2%**） |
| **[v44 · 16](../logs/qwen-service/cpu-final44.log)** | **0.127** | **3.156** | **20.801** | **20.279** | **48** | **16** | **5.26×** | **1.64×** |

> **口径说明**：v44 使用 `-C target-cpu=native` 编译，启用了 16-row AVX-512 VNNI 权重重排（`repacked_bytes = 2,545,867,520`）、FP16 KV Cache 与在线无损推测（64 token 中 16 个被模型逐位验证采纳，总前向从 65 次降至 48 次），`gpu_rows = 0`、`gpu_bytes = 0`。

复现命令（在 `D:\ai\aios\aios-inference` 目录）：
```powershell
$env:RUSTFLAGS = '-C target-cpu=native'
cargo build --offline --locked --release --features host --example cpu
& .\target\release\examples\cpu.exe ..\models\Qwen3-4B-Instruct-2507-Q4_K_M.gguf auto,16 3 0 64 3000
```

### 2. 引擎核心模块演进清单

| 能力域 | 核心源码文件 | 落地内容 |
| --- | --- | --- |
| **裸机 `no_std` 核心与 FP16 KV** | [core.rs](../aios-inference/src/core.rs)、[token.rs](../aios-inference/src/token.rs) | KV Cache 由 FP32 改为 **FP16 (`u16`)**，引擎总占用降至 **`< 26 MB`**；新增在线无损 `SpecCache`（128 槽 bigram+unigram）、`embed_semantic_64`（2560→64 维表查嵌入 `< 0.1 ms`）、`continue_rolling_with` 保留 `last_token` 滚动续写；分词窗口严守 **`128B`** |
| **SIMD 分级与权重重排** | [kernel/wide.rs](../aios-inference/src/kernel/wide.rs)、[host/transposed.rs](../aios-inference/src/host/transposed.rs) | 按 `CPUID` 自动分级 AVX-512 VNNI / AVX2+FMA / SSE2（仅在 `avx512vnni=1` 时启用 512-bit 路径，避免 VMware 下无 VNNI 的 ZMM 降频）；宿主机侧实现 16-row 权重重排与批量 Prefill |
| **多模型格式与 MoE 通用路径** | [host/generic.rs](../aios-inference/src/host/generic.rs)、[host/gguf.rs](../aios-inference/src/host/gguf.rs)、[host/safetensors.rs](../aios-inference/src/host/safetensors.rs)、[host/onnx.rs](../aios-inference/src/host/onnx.rs)、[host/aios_fmt.rs](../aios-inference/src/host/aios_fmt.rs) | 支持通用 GGUF（含 MoE 多路连续批处理）、Safetensors、ONNX、AIOS-FMT 原生零拷贝格式 |
| **混合精度 / 长上下文 / 多架构** | [precision.rs](../aios-inference/src/precision.rs)、[mixed.rs](../aios-inference/src/mixed.rs)、[host/kvcache.rs](../aios-inference/src/host/kvcache.rs)、[host/frontier.rs](../aios-inference/src/host/frontier.rs)、[arch.rs](../aios-inference/src/arch.rs) | 支持 `f32/f16/f8/f4/f2/int32/int16/int8/int2` 等 11 种混合精度、长上下文 KV 分块、前沿架构（MLA / 线性注意力 / 1-bit）以及 x86 / ARM64 / RISC-V RVV / LoongArch LASX 后端代码（注：非 x86-64 真机速度未在实体异构机上实测） |

---

## 二、裸机 AIOS 操作系统深度接入（`desktop-c`，v44）

### 1. 内核、并发与体积/内存压缩
- **SMP + 零 XSAVE 快路径**（[ring.rs](../desktop-c/src/arch/ring.rs)、[smp.rs](../desktop-c/src/arch/smp.rs)）：自动检测 `CPUID(7,0)` / `CPUID(0xD,0)`，按需设置 `XCR0=0xE7`（VNNI）或精简 `XCR0=0x07`（AVX2+FMA）；SMP 派发 `syscall 75/76` 走零 XSAVE 快路径；AP 栈从 32 KiB 减半至 **16 KiB**。
- **UEFI 与显存加速**（[uefi/qwen.rs](../desktop-c/src/uefi/qwen.rs)、[ring.rs](../desktop-c/src/arch/ring.rs)）：模型加载块步长 `1 MB → 16 MB`（UEFI BlockIo VMEXIT 减少 **93.8%**）；引擎暂存区 `SCRATCH_PAGES: 24 → 13`（**48 MB → 26 MB，-45.8%**）；桌面显存提交改为 **64-bit 脏扫描线差分刷新**并关闭非诊断态 `INPUT WAIT` 逐像素串口打印。
- **字库与镜像极致瘦身**（[desktop_paint.rs](../desktop-c/src/desktop_paint.rs)、[Cargo.toml](../desktop-c/Cargo.toml)）：21,296 个汉字字形从 4-bit 压为 **2-bit 抗锯齿**（`4.60 MB → 2.30 MB，-50.0%`）；全系统消除缺字回退 `?` 乱码（Unicode 符号自动折叠、emoji 安静跳过）。

| 体积 / 内存指标 | 优化前基线 | v44 实测 | 变化 |
| --- | --- | --- | --- |
| `aios-boot.efi`（UEFI 内核） | 5.14 MB | **2.76 MB** | **-46.3%** |
| `boot-flat.vmdk`（ESP 启动盘） | 16.00 MB | **6.00 MB** | **-62.5%** |
| `user-workbench.elf`（Ring-3 应用内存） | 197 页 (788 KB) | **114 页 (456 KB)** | **-42.1%** |
| `AIOSROOT.BIN`（根包） | 908 KB | **584 KB** | **-35.7%** |
| 引擎暂存区 (`SCRATCH_PAGES`) | 48 MB (24 页) | **26 MB (13 页)** | **-45.8%** |

### 2. AIOS Agent Harness 与开放能力协议 `AIOS-CAP/v1`
- **纯 `no_std` 零堆 Agent Harness**（[agent_harness.rs](../desktop-c/src/agent_harness.rs)、[model_ui.rs](../desktop-c/user/model_ui.rs)）：
  - **2 级语义记忆缓存**：L1 精确归一化哈希（Release 实测 **`442 ns/op`**）+ L2 64 维神经余弦/SimHash 语义缓存，带 `state_epoch` 易变状态自动失效。
  - **按需动态懒加载（`lazy_load_domain`）**：开机 **0 工具注册、0 预枚举 syscall、0 预计算向量**，按 `decompose_intent()` 解析出的目标域首次按需加载对应工具与 `.aiospkg`。
  - **严格 `128B` 断句搬运 + 真实 EOS 判定**：长输入经 `split_clauses(<=96B)` 断句搬运，输出经 `relay_sentence_split()` 断句搬出，并以引擎真实 `<|im_end|>` 信号 `qwen_is_complete()` 作为唯一结束真值，杜绝误续写死循环。
- **开放第三方能力协议 `AIOS-CAP/v1`**（[aios_cap.rs](../desktop-c/src/aios_cap.rs)）：
  - 192 字节定长二进制协议（`MAGIC = "AIOSCAP1"` + FNV-32 完整性校验 + `ReadOnly / Mutate / Sensitive` 权限分级 + DeepLink），支持**模式 A（动作词直达打开应用）**与**模式 B（对话直接回答 + 一键 `[ 前往：<应用> ]` 跳转按钮）**。
- **AI 原生多应用桌面**（[desktop.rs](../desktop-c/user/desktop.rs)、[workbench.rs](../desktop-c/user/workbench.rs)）：
  - 桌面 2×4 应用图标 + Windows 风格全局底部任务栏（内置全局 Harness 输入框 + 8 应用运行态下划线指示条）+ 终端内置 Harness + 窗口 `分`（双窗分屏）/ `─` / `□` / `X` 控件 + 上下滚动。

---

## 三、实测验证与覆盖边界

### 已实测通过
1. **VMware 实机性能**：4 轮推理从 SSE2 单核 `24.452 s` 提速至 SMP8 AVX2+FMA `3.785 s`（**6.46×**）；v44 桌面实测生成速率达 **`14.8 tok/s`**（相比接入初期 `9.2 tok/s` 提升 **+61%**）。
2. **VMware 真机启动自检**（[aios-latest-serial.log](../desktop-c/dist/aios-latest-vmware/aios-latest-serial.log)）：最新 `boot.vmdk`（`AIOS BOOT ROOT VERIFIED bytes=583690`）在 VMware 无头开机实测通过 `QWEN SHA256 PASS → SMP ONLINE cpus=8 → MOUSE ready=true → PACKAGE INSTALL PASS count=2 → UI_DRAW PASS desktop frame`，零 Panic、零 Page Fault。
3. **宿主机自动化测试**：
   - `agent_harness`：**9/9 PASS**（含 24 场景真实中文/英文语义准确率 **`24/24 = 100%`**、单次解析 **`1.96 µs`**、L1 缓存 **`442 ns/op`**、`AIOS-CAP/v1` 编解码与篡改拦截、截断自动续写与严格 128B 断句断言）；
   - `display`：**15/15 PASS**；`qwen_projection`：**3/3 PASS**；`qwen_service`：**29/29 PASS**（合计 **56/56 PASS**）。
4. **真机 Qwen3-4B 实况三问验证**：`ask.exe` 实跑「性能配置 / 网络配置 / 当前任务」全部准确输出。

### 明确未覆盖边界
- 非 x86-64 芯片后端（ARM64 / RISC-V / LoongArch）仅有源码实现，未在对应实体真机跑基准。
- `desktop-c` 总代码量目前仅清理了无用代码与大数组，未删除受 45 套既有集成测试覆盖的核心驱动/存储模块（如需实现总 LOC -50% 需另立精简 profile）。
- VMware GUI 下的多应用分屏点击与视觉手感由人工在桌面窗口验收，无头自检仅覆盖内核、驱动、模型校验与首帧渲染。
