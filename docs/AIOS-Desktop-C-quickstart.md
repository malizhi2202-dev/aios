# AIOS Desktop C 使用指南

2026-12-13 · VMware 库中已重新加入 AIOS Desktop C - 2026.12.13。使用 3072 MiB 来宾内存、独立模型盘和原服务盘。已核实来宾加载 Qwen3 4B，用户确认看到桌面。

开机先读取并校验约 2.5 GB 的模型，期间窗口可能短暂空白。出现桌面后可输入 `你好` 或 `1+2=?`。来宾用 CPU 推理，Esc 停止生成。模型生成的文字不会自动执行。中文、文件和终端操作见下文。

## 用拼音输入

点一下来宾里的对话框，按 Tab 切换右上角的「英文 · 直接输入」和「中文 · 拼音」。也可点右上角切换。终端和对话框分别记住输入方式。Windows 的输入法不会把中文字直接送进这个来宾。

1. 键入 `nihaoshijie` 后按空格，输入框会出现「你好世界」。
2. 每页显示 5 个候选。点「下页」或按 →、↓、PageDown、等号翻页，点「上页」或按 ←、↑、PageUp、减号返回。Home 和 End 分别跳到第一页和最后一页。点候选字、按 1 到 5 选当前页的字，或按空格选首字。长拼音可以分几次选字。按退格改拼音，Esc 清空当前拼音。输入法有常用短语和 401 个拼音音节，长句需要自行选词。
3. 确认候选条已消失，再按 Enter 发送。输入英文命令前按 Tab 切回英文。

例如输入 `shi`，按 → 进入第 2/14 页，再按 3 得到「试」。输入 `nihao` 时首页是词组，下一页开始按首个音节选字。翻到第 3 页选 2 得到「倪」，剩余 `hao` 可以继续选。终端有相同操作。

[翻页截图](../desktop-c/dist/qwen-dialog-7iwq5up1/second.png) · [终端拆选](../desktop-c/dist/qwen-dialog-7iwq5up1/terminal.png) · [查看来宾的中文输入画面](../desktop-c/dist/qwen-dialog-mci2gexz/chinese.png)

## 创建文件

在对话框输入 `Can you help me create a file?` 或切到拼音输入 `chuangjianwenjian` 并按空格，然后按 Enter。没有指定名字时会提议创建空文件 `note.txt`。也可以用 `Please create a file named demo.txt` 指定文件名。

在确认框点击「创建」或按 Ctrl+A，按 Esc 或 Ctrl+X 取消。不会覆盖同名文件。Ctrl+F 查看文件，Esc 返回。在任务会话中 Ctrl+F 显示该任务工作区，按 Ctrl+N 回到新对话后再按 Ctrl+F 可查看本地文件。终端的 `ls` 和 `cat` 访问本地工作区。文件保留在来宾的服务盘上，主机桌面不会出现这些文件。

[创建确认](../desktop-c/dist/qwen-dialog-mci2gexz/zh-review.png) · [实测文件列表](../desktop-c/dist/qwen-dialog-mci2gexz/zh-files.png)

## 终端

按 Ctrl+T 打开终端。以下命令逐行输入，每行按 Enter。创建时需要确认，之后再输入下一条命令。

```text
help
apps
tasks
create hello.txt hello
ls
cat hello.txt
gui
```

`create` 的文件名最多 31 个 UTF-8 字节，支持字母、汉字、数字、点、短横线和下划线。内容最多 96 个 UTF-8 字节。本地工作区最多 8 个文件。`touch empty.txt` 可创建空文件。暂未提供通用文件编辑器、删除或覆盖命令。

需要审批的示例可以输入 `task run approve:demo`，然后输入 `tasks` 查看实际任务编号。如果编号是 2，输入 `task approve 2` 或 `task cancel 2` 二选一。批准并完成后可以输入 `task show 2`、`task export 2 result.txt`。导出的文件在任务自己的工作区。普通任务可用 `task run echo:hello`。`history` 查看最近几条命令，上下键找回本会话命令，`gui` 返回对话。

[最新版 Help](../desktop-c/dist/qwen-dialog-mci2gexz/help.png) · [读取文件](../desktop-c/dist/qwen-dialog-mci2gexz/cat.png)

## 验证和回退

创建操作仅解析用户主动输入的有限中英文句式。模型的回复不能直接执行。对话、文件操作和任务指令的能力范围不同。这里使用 AIOS 原生命令，未提供 Bash、PowerShell 或任意自然语言自动化。

- 启动盘 SHA-256 为 `990E62CC571F7072C2CC9EB97A4E3C2E556B7E41215B75A159F09B66C4A2B895`。旧盘备份在 `VMware/AIOS-Desktop-C/boot-flat.vmdk.pre-ime-pages.bak`。安装时服务盘散列保持不变，升级前的配置备份为 AIOS-Desktop-C.vmx.pre-qwen.bak。
- 最新版 [VMware 实机启动记录](../desktop-c/dist/ime/installed-vm.log) 和 [QEMU 翻页记录](../desktop-c/dist/ime-compact.log)。266 项 Rust 测试通过。图形审批取消首次持久化返回 -5，单独重跑通过，原因未定。复测命令为 `python scripts/test-qwen-dialog.py dist/ime/boot.vmdk --desktop --paging`。
- 以下为上一版本的验证记录。
- [VMware 256 MiB](../desktop-c/dist/m33-vmware-cdab39dc34a0/m33-vmware-result.txt) 和 [VMware 3 GiB 加模型盘](../desktop-c/dist/m33-vmware-1765cb8a57d5/m33-vmware-result.txt) 均验证至首帧和等待输入。后者还验证模型 SHA-256 和只读映射。两次都是临时后台测试，结束时关闭。截图来自 QEMU 的隔离服务盘，示例文件不会写到用户的磁盘。
- [文件操作测试](../desktop-c/dist/desktop-ux.log) · [Rust 测试](../desktop-c/dist/ux-tests.log) · [图形审批和会话](../desktop-c/dist/usability/desktop-actions.log)
- 复测可在 desktop-c 下运行 `cargo test --offline --locked --features guest-qwen` 和 `python scripts/test-qwen-dialog.py dist/usability/boot.vmdk --desktop --timeout 65`。
- [本次库内虚拟机启动记录](../desktop-c/dist/desktop-c-installed-4b.log) 包含本次启动的模型校验、映射、首帧与输入唤醒标记。
