# AIOS 融合桌面与源码精简设计

> **最新版本**　见 [来宾小模型、主机 Qwen3 4B、异步预取和日志](AIOS-native-inference.md)。下文记录更新之前的验证结果。

中文桌面已在 desktop-c 中实现并分项验证。配套的 [1280 × 800 静态稿](AIOS-desktop-C.svg) 使用示例数据。目标为 AIOS 来宾内的原生 Rust 桌面。

## 2026-12-13 输入更新

在 VMware 库中启动已有的 `AIOS Desktop C - 2026.12.13`。本次只换启动盘，保留服务盘。启动盘与 VMware 后台启动验证使用的磁盘 SHA256 均为 `C88CF42A584BE81D2963FB3F4C8321DB9391E48282BCCBC495D92C3F5B2F9C5C`。旧启动盘备份在同目录的 boot-flat.vmdk.pre-focus.bak。当前工作台使用 128 / 128 页，后续增加功能前需要留出空间。

- 鼠标优先协商 [VMware 绝对坐标](https://github.com/torvalds/linux/blob/master/drivers/input/mouse/vmmouse.c)，失败时使用相对移动。连续移动可以合并，保留按下和松开。单纯移动时局部更新光标。
- 点击对话输入区，英文模式直接输入 `hello` 并回车。点击语言标签或按 Ctrl+空格切换拼音，输入 `nihao`，空格确认“你好”，再按回车发送。拼音使用有限词表。问候回复在界面标注为本地回复，不会提交任务或触发审批。完整 Shell 仍用 Ctrl+T。
- [中文截图（QEMU）](../desktop-c/dist/focus-nihao.png) 和 [英文截图（QEMU）](../desktop-c/dist/focus-hello.png)。[输入单测](../desktop-c/dist/input-green.log) 9 项、QEMU 回归 6 组通过，包括 [点击审批与取消](../desktop-c/dist/focus-click.log) 和 [拼音](../desktop-c/dist/focus-pinyin.log)。[VMware 启动串口](../desktop-c/dist/m33-vmware-1d250b12c7b4/m33-vmware-serial.log) 记录了 `AIOS MOUSE absolute=true`，人工手感待确认。
- 12B 推理实验和 R1 固定小模型各自独立验证，详见 [运行说明](AIOS-Gemma12-host.md)。

## 日常操作

启动时对话居中，右侧显示任务。图中展示打开终端后的平铺布局。底栏负责启动和切换对话、文件、终端、应用、设置。窗口可移动、最小化、最大化并恢复。窄屏将任务收进侧栏，终端可独占屏幕。关闭视图保留后台任务，取消需明确选择任务。

对话、任务中心、Shell 通过工作区和任务句柄读取同一状态。审批卡显示动作、目标、作用范围和任务编号。Ctrl+A 和 Ctrl+X 仅作用于当前聚焦的可审批或可取消任务，失效后刷新，不自动转向其他任务。切换工作区时隔离历史、草稿、候选词、终端与审批。仅向当前焦点发送按键。

Ctrl+T 切换完整原生 Shell，保留命令历史和 gui 返回。拼音候选跟随输入框。Ctrl+V 开始或结束录音，分别提示录音中、静音、采集失败、转写不可用。识别文本先进入可编辑草稿。模型适配完成前保留已有命令语法，无法识别的输入不执行。示例中的自然语言导出需后续模型能力。

## 实现边界

从 M33 的 user/workbench.rs 提取视图状态、布局、事件分发与渲染。保留 src/shell.rs、src/input、src/workbench.rs 的解析及授权边界。现有每批最多 32 条命令，每条文本 128 字节。多批暂存后整帧提交，测试中文字符边界、遮挡恢复、长文本滚动和连续输入无闪烁。验证来宾鼠标事件、命中测试、拖动与键盘导航。未接入的入口显示不可用及原因。R1 共享页与原 IPC 的验收差异单独跟踪。

## 减量与验证

以 [盘点](AIOS-20261213-inventory.md) 为初始口径。在独立目录验证公共源文件加阶段清单的方案。对完整字节相同的文件用内容散列索引，保留不同版本。构建时恢复原相对路径，逐文件核验 SHA-256，缺失或篡改必须拒绝。已验收目录先保留作比对。维护代码统计包含新增清单、还原逻辑和桌面代码，另报实际磁盘文件和单版本代码量。不得用删测试、压行或隐藏历史副本计入降幅。

先验证旧功能等价，再引入新桌面。分别记录精简前、精简后和新桌面完成后的行数。目标为维护源码不超过 55,806 非空行。如新增逻辑超出预算，继续抽取公共逻辑，不裁撤功能。主机回归覆盖缓存上限、退出清理和权限。隔离 QEMU 与 VMware 用专用文件盘验证工作区切换、审批与取消、终端、输入、语音错误和窗口重绘。失败和未运行项分开记录。

## 2026-12-13 原生桌面实测

[首页](../desktop-c/dist/studio-home.png) · [审批](../desktop-c/dist/studio-pending.png) · [窄屏](../desktop-c/dist/studio-compact.png) · [文件](../desktop-c/dist/studio-files.png) · [应用](../desktop-c/dist/studio-apps.png)

以上截图来自 QEMU。宽屏显示最近任务，1024 × 768 下收起左侧栏，右上仍可选择任务。示例只填入草稿，点击发送或按回车才提交。设置可切换拼音并查看快捷键。语音仍使用测试转写接口。窗口控制限于终端，文件和应用列表只读。

界面布局和输入见 user/desktop.rs、user/workbench.rs，整数绘制器见 src/desktop_paint.rs。修改中文文案后用 PowerShell 7 执行 scripts/build-desktop-type.ps1 再重新构建用户程序和 EFI。生成器使用本机 Noto Sans SC、Noto Sans SC Medium 与 Cascadia Mono，生成字形覆盖率及 ASCII 字宽。当前字库只覆盖内置文案、拼音词表和基础 ASCII。

主机 29 项通过。QEMU 图形审批、鼠标审批、拼音、终端审批、窗口操作和窄屏提交均有通过记录。另两次出现安装提交 -5 和导出 -1001，见 dist/studio-interactive-denied.log、dist/studio-approval-uncertain.log。独立新盘重跑通过，存储问题未定位。VMware 仅验证启动、首帧及等待输入，见 dist/m33-vmware-4417e6820400。

## 2026-12-13 最近对话与草稿

[切回含拼音候选的草稿](../desktop-c/dist/sessions-draft.png) · [回看已归档结果](../desktop-c/dist/sessions-archive.png)

- 在对话视图按 Ctrl + N 回到新对话草稿，按 Ctrl + ↑ / ↓ 切换最近对话。宽屏也可点击左侧列表。绿点表示对话或终端有未提交的输入。拼音模式、候选、光标和终端历史按任务句柄与工作区编号分别保存。
- 来宾内存保留最近 8 条任务记录和一份新对话草稿。重启后清空。满额时优先保留内核仍列出的任务，淘汰最早不在任务列表中的记录和相关草稿。记录属于当前工作台所有者，不构成多用户安全隔离。
- 内核复用任务槽后，原结果保留在本地历史中，原审批及导出入口关闭。发送消息会创建新任务。正在录音时不能切换会话。已完成的有效任务可以点击导出结果或按 Ctrl + E 写入 result.txt。
- 工作台 ELF 采用体积优化，当前页表、栈和装载段合计 127 / 128 页。构建脚本会检查页数，超出限制时停止。

本次构建的主机 66 项测试及 QEMU 6 组回归通过。日志为 desktop-c/dist/sessions-{host,drafts,interactive,desktop-actions,pinyin,approval,compact}.log。drafts 使用 AIOS_CLICK_APPROVAL=1 和 AIOS_CHECK_SESSIONS=1 执行 desktop-actions-smoke，验证点击审批、导出和取消，并对比草稿切换前后的来宾截图区域。sessions-click.log 是修复审批后刷新时序之前的失败记录。VMware 证据位于 m33-vmware-c93d27ba44ae，仅验证启动、首帧和等待输入，未进行交互验收。此前单独记录的间歇性存储错误仍未定位。
