# AIOS Desktop C 来宾内 Qwen3 4B 试用版

> 最新桌面操作和安装状态请看 [Desktop C 使用指南](AIOS-Desktop-C-quickstart.md)。下文保留上一版验证记录。

2026-12-13 · 实验版本 · R1 原定延迟验收仍未通过

## 试用范围

在升级后的 AIOS 桌面确认状态栏显示「Qwen3 4B · 来宾 CPU 已就绪」。在对话区输入 `1+2=?` 并按 Enter。按 Ctrl+空格切到拼音，输入 `nihao`，空格选中「你好」，按 Enter 发送。拼音依赖现有小词典。Esc 停止生成，Ctrl+N 清空当前对话和模型缓存，Ctrl+左右键回看工作台最近 6 轮。Ctrl+T 切换 Shell。缺少模型盘会回退到原有小型字符模型，无法用该模式验证 4B。

启动时会同步读取并校验权重，桌面出现前可能要等待一段时间。当前来宾使用单个虚拟 CPU 和 3072 MiB 内存。模型输出只进入对话区。用户主动输入的 `echo:hello` 和 `approve:demo` 仍走原有任务流程。

## 实现与边界

- [启动加载](../desktop-c/src/uefi/qwen.rs) 通过 UEFI 块设备按 1 MiB 读取，共 38 组。只接受已固定的 Qwen3-4B-Instruct-2507-Q4_K_M 文件，原始长度 2,497,281,120 字节，SHA-256 为 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`。磁盘尾部对齐填充不参与散列。加载失败会释放已分配的模型页。
- [来宾内核](../desktop-c/src/arch/ring.rs) 仅把权重映射给工作台，使用 1191 个只读、不可执行的 2 MiB 页，另留 48 MiB 可写、不可执行工作区。任务切换保存浮点及 SSE 状态。
- [自研 Rust 推理](../desktop-c/user/qwen/mod.rs) 使用固定张量布局、字节 BPE、36 层、32 个查询头和 8 个 KV 头，分块预填充上限 8 个 token，SSE2 执行 Q4_K / Q6_K 投影。贪心生成，复用完全匹配的前缀 KV，保留能放进上下文的完整历史轮次。超过窗口时丢弃旧轮次，取消或截断的回复不参加下一轮。
- [工作台](../desktop-c/user/model_ui.rs) 输入上限为 128 个 UTF-8 字节，总上下文 128 个 token，单轮输出最多 64 个 token 或 256 字节，最多显示 7 行。字库覆盖基本汉字和常见标点，表情等缺字仍可能显示问号。会话在内存中。试用版串口输出推理阶段、输入字节数、输出 token 数和取消标记。测试版另有固定测试题的 token 编号。不要把测试包当作试用版安装。
- 不依赖宿主 Ollama、网络或 Python 推理。主机引擎的异步预取、CUDA、显存分层、加密衰减日志仍只在主机侧。来宾当前一次性加载模型，尚未实现异步分层读盘、长上下文及持久化对话日志。
- 当前裸机目标单独编译使用 SSE2 的对象，和工作台之间只传递指针、整数和回调。工具链警告覆盖 soft-float 的方式未来可能失效。升级编译器前应改为原生支持该 ABI 的目标并重新执行来宾验证。

## 证据

| 项目 | 结果 |
|---|---|
| [VMware 自动问答串口](../desktop-c/dist/m33-vmware-5bde985d1c9c/m33-vmware-serial.log) | 磁盘校验、映射和 4 轮生成通过，最后出现 `stage=9 count=1 value=1`。测试断言检查加法回答前缀、中文问候前缀、乘法结果 161，以及紧接着的追问 162。 |
| [VMware 试用版](../desktop-c/dist/m33-vmware-1be6f7392e50/m33-vmware-result.txt) | 关闭自动问答，启动包 680,634 字节，工作台 155/176 页。验证模型、桌面和输入等待。VMware 截图需要来宾登录，未获得截图。后台测试结束后运行列表恢复。 |
| [量化投影](../desktop-c/dist/q4-quant-after.log) | 对照标量结果测试 Q4_K 和 Q6_K，包含极端数据。[修复前](../desktop-c/dist/q4-quant-before.log) Q6_K 最后四路相加溢出，改为 64 位求和后 3 项通过。 |
| [输入测试](../desktop-c/dist/q4-input.log) | 12 项键盘和 3 项指针测试通过，覆盖生成期间取消并保留其他按键和鼠标事件。 |
| [完整键盘输入](../desktop-c/dist/qwen-dialog-xdsghiya/input.png) 和 [回复截图](../desktop-c/dist/qwen-dialog-xdsghiya/answer.png) | QEMU 在 Q6_K 求和修正前启动的试用版，启动盘为 `2346701020B59B714A92F90BD0C67868E6A32241F87687E0691BB54E4AEE3287`。自动按键输入「你好」，来宾生成 10 个 token。末尾笑脸显示为问号。TCG 软件模拟下加载至桌面用时 241 秒，对话约 226 秒，仅用于检查画面和键盘路径。[过程](../desktop-c/dist/q4-dialog.log) |
| [修正后回退测试](../desktop-c/dist/q4-wide/) | 最终启动盘在无模型盘时通过交互、拼音、Shell 审批、图形审批与取消 4 项测试。 |
| [修正前回退测试](../desktop-c/dist/qwen-release-regression/) | QEMU 的拼音、Shell 审批、图形审批、导出、取消通过。首次交互测试在应用包安装 op=25 返回 -5，随后同一镜像连续三次通过。保留 interactive.log 和 echo1.log 至 echo3.log。首次错误根因待查。 |

试用启动盘 SHA-256 为 `1C6ED1D2AFE0F063D499FDE3CCBE1D6CFF37B61C3D67EFE0BC3524BBA69F1B1E`。

## 构建与复测

在仓库的 Rust GNU 离线环境下进入 desktop-c，使用 PowerShell 7。构建脚本读取本地 models 目录。仅重新生成字库时需要已安装的 Noto Sans SC 和 Cascadia Mono。

```powershell
./scripts/build-qwen-disk.ps1
$env:AIOS_GUEST_QWEN='1'
$env:AIOS_QWEN_SMOKE='1'
./scripts/build-task-bundle.ps1 -M33Workbench -M33Interactive
cargo build --offline --locked --release --target x86_64-unknown-uefi --features uefi,guest-qwen --bin aios-boot
./scripts/test-m33-vmware.ps1 -DesktopBoot -Qwen -QwenSmoke -TimeoutSeconds 210
$env:AIOS_QWEN_SMOKE='0'
./scripts/build-task-bundle.ps1 -M33Workbench -M33Interactive
./scripts/test-m33-vmware.ps1 -DesktopBoot -Qwen -TimeoutSeconds 95
cargo test --locked --offline --features guest-qwen --test keyboard --test desktop_pointer --test qwen_projection
```

本次只完成试用盘验证，原 VMware 库中运行的 256 MiB 实例尚未更新。使用第二次测试输出的 EVIDENCE 目录作为 Release。下列命令只检查这次构建。安装前必须关闭 Desktop C，不能挂起。安装脚本拒绝在线改盘，保留启动盘与配置的 .pre-qwen.bak 备份，不替换 service-flat.vmdk。

```powershell
./scripts/install-qwen-vm.ps1 -Release dist/m33-vmware-1be6f7392e50 -CheckOnly
python scripts/test-qwen-dialog.py dist/m33-vmware-1be6f7392e50/boot.vmdk
```
