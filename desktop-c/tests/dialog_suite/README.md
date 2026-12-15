# AIOS 工作台回归测试

这套测试覆盖断网 VMware 来宾中的系统问答、多步骤操作和其他问题。测试代码只链接到临时目录下的工作台。保留来宾应用的路由、缓存、输入校验、工具处理、推理与绘制逻辑，批量输入绕过物理键盘和输入法组词。操作题中的 @ 指令由测试驱动发送给来宾的事件处理函数。测试程序使用原内核的串口诊断接口记录本题集的提问编号、回答、状态和面板。不要把这种测试启动盘用于日常对话。

## 单文件基线

[aios-1500.json](aios-1500.json) 保存修复前的 1,500 项完整题集、参考答案、断言和实测记录。可使用 replay.cjs 从这个文件生成复测输入。复测只取问题和期望，不会把历史答案或判定传给工作台。批次名必须未使用，含窗口断言的批次名以 flow 开头。

从 desktop-c 目录执行，先按下文准备专用测试环境并确认实验目录的内核和源码是要测的版本。

```powershell
node tests/dialog_suite/replay.cjs flow-check 1001-1200
./tests/dialog_suite/build.ps1 -Batch flow-check
node tests/dialog_suite/replay.cjs qa-check 1-1000 1494-1500
./tests/dialog_suite/build.ps1 -Batch qa-check
```

每次仅启动一个批次。等两个批次各自的串口日志出现 stage=88 后，运行 `node tests/dialog_suite/regression.cjs qa-check flow-check` 导出复测报告。它按题号对照原题、逐步调用 scoreStep、检查工作台是否错误切换面板或输入法，并核对每轮回收站计数。只读问题需要核实实际内容，不能凭零生成或命中关键词判定正确。

## 1,500 项整套复测

这次完整复测包含三批。每轮对同一份 aios-1500.json 执行以下命令，在不同版本上换用新的批次名。先按下文准备隔离环境，确认暂存目录和内核与待测版本一致。

```powershell
node tests/dialog_suite/replay.cjs v5sys 1-1000
node tests/dialog_suite/replay.cjs flowv5 1001-1200
node tests/dialog_suite/replay.cjs v5chat 1201-1500
```

各批分别构建并在 VMware 上运行至 stage=88。复核时，每道问答记录 hash、why，可选 issue 分类。hash 用 score.cjs 的 digest 从问题、实答、面板、输入法和参考生成。用题号作为 JSON 对象的键。只复用摘要相同的判定，缺失或变化时须重新核对。自动检查独立于这些语义判定，含长度限制、来宾状态和操作断言。对于题面阿拉伯数字明确限定的字数，按去除空白后的 Unicode 字符数计算，含标点。超长拒绝按输入边界判定。设备无接口且未给出所问状态按未通过记录。问答判定由 AI 助手复核，原文可查。

首轮为 allsys、flowall、allchat，第二轮为 v5sys、flowv5、v5chat，第三轮为 mssys、flowms、mschat。第四轮为 rcsys、flowrc、rcchat。四轮复核文件保存在 output/qa1500-full-20261215，脚本拒绝覆盖已有轮次 JSON。要重新生成对照页，直接运行最后两条命令。扩展集的首次成绩与回归成绩成对提供，分别保存为 holdout.json 和 holdout-replay.json。

```powershell
$dest='../output/qa1500-full-20261215'
node tests/dialog_suite/full-replay.cjs allsys flowall allchat "$dest/round1-review.json" "$dest/round1.json"
node tests/dialog_suite/full-replay.cjs v5sys flowv5 v5chat "$dest/round2-review.json" "$dest/round2.json"
node tests/dialog_suite/full-replay.cjs mssys flowms mschat "$dest/round3-review.json" "$dest/round3.json"
node tests/dialog_suite/full-replay.cjs rcsys flowrc rcchat "$dest/round4-review.json" "$dest/round4.json"
node tests/dialog_suite/milestone.cjs "$dest/round3.json" "$dest/round4.json"
node tests/dialog_suite/milestone.test.cjs $dest
node tests/dialog_suite/comparison.cjs $dest
node tests/dialog_suite/verify.cjs $dest
```

## 新里程碑的必跑清单

在 desktop-c 目录用同一个 PowerShell 7 会话设置 `$env:AIOS_QA_LAB='qa-actions-05'`（标识实际使用小写英文、数字或连字符，例如 qa-actions-05），使用新目录隔离工作区，准备、回放、构建和评分都要使用同一设置。未设置时使用历史默认 qa1500。每次先固定源码、内核和模型版本，冻结后运行以下命令一次，保存新文件和随机种子。

```powershell
node tests/dialog_suite/generate-operations.cjs random 100
```

脚本读取所有既有 ID，以新的随机种子抽取操作、参数与步骤组合，按规范化的整段操作序列去重。数量可调整。每轮把固定集和所有 holdout-NNN.json 一起实测，按各文件的实际首尾 ID 独立建批。已用新题调试时，保留首次结果作为对照，修复版重跑所有题并再留新随机题。禁止重抽直至通过。首测出现的失败须记录并跟进。

第三批为 200 个已知场景（867 步），第四批为 100 个随机场景（500 步）。每个场景均为 4 或 5 步。第三批使用预置一个文件的隔离服务盘，目录有顺序依赖。窗口 mask、分屏、最大化和终端可见性由来宾 stage=89 记录。操作题每一步均使用 scoreStep，纯场景扩展的语义复核文件使用空 JSON 对象。只检查如实反馈的能力边界单列。该驱动不验证物理按键、麦克风和真实充电设备。

当前版本 all-sets.cjs 要求所有题集完整、新随机批存在。早期三轮与四轮的历史清单没有后续扩展集，使用 milestone.test.cjs 验证历史证据；旧的单轮命令仅用于复现当时的记录。新增批次使用下文的清单格式，补齐固定集和每一批扩展。

## 防止回归和过拟合

每个里程碑全量运行固定题集和已公开的扩展集。把每轮报告路径写入清单，路径相对于清单文件。以第四轮为例，上一版清单为 `{"fixed":"round3.json","holdout-001":"holdout.json"}`，本版为 `{"fixed":"round4.json","holdout-001":"holdout-replay.json","holdout-002":"blind.json"}`。保留每版清单，用上次归档的清单与本版比较。

```powershell
node tests/dialog_suite/all-sets.cjs $previousManifest $currentManifest
```

脚本扫描 holdout-NNN.json，要求本轮报告覆盖所有文件并逐题检查。首次加入的题集单列 firstRun，从下一轮开始对比。旧题退步、漏测、复用上轮日志或题号不连续都会导致命令失败。无新增失败仍可能有遗留问题。

只检查固定集时执行 `node tests/dialog_suite/milestone.cjs 上一版.json 当前版.json`，出现缺项、判定缺失或退步时返回非零。regressed 是从通过转失败的编号，recovered 是本版修复的编号，remaining 是所有未通过项。脚本同时核对上下文、原始断言及每步状态。不要将高通过率当作无回归。

首次扩展 [holdout-001.json](holdout-001.json) 为 150 项（编号 1501–1650），包括 80 道系统题、50 道其他问答和 20 个操作场景。先固定候选代码，再设计问题与参考答案。新题不参与该版本的调试。首次测试单列成绩，之后作为已知回归集。第二批 [holdout-002.json](holdout-002.json) 在第四轮代码和启动盘冻结后拟定，编号 1651–1700，共 25 道系统题、15 道通用问答和 10 个场景。此批不参与本轮调试。新增文件从当前最大文件序号和题号接续，保留旧编号。对新问答检查重复、等义改写与不同语义的近似问题，兼顾未见场景和多轮对话。批量测试存在模板相关性，不代表真实用户总体准确率。

```powershell
node tests/dialog_suite/replay.cjs flowblind 1651-1700
./tests/dialog_suite/build.ps1 -Batch flowblind
# 运行隔离虚拟机并独立复核后
node tests/dialog_suite/extension.cjs holdout-002 flowblind "$dest/blind-review.json" "$dest/blind.json"
node tests/dialog_suite/replay.cjs flowholdout1 1501-1650
./tests/dialog_suite/build.ps1 -Batch flowholdout1
# 运行隔离虚拟机、等串口结束并复核实答后执行
node tests/dialog_suite/extension.cjs holdout-001 flowholdout1 "$dest/holdout-review.json" "$dest/holdout.json"
# 第四轮在同版代码下再次执行本批次，复核后检查退步
node tests/dialog_suite/replay.cjs flowextra 1501-1650
./tests/dialog_suite/build.ps1 -Batch flowextra
node tests/dialog_suite/extension.cjs holdout-001 flowextra "$dest/holdout-replay-review.json" "$dest/holdout-replay.json" "$dest/holdout.json"
```

以后复测同一扩展集时，使用新批次名和新的结果路径，末尾追加上一版的扩展结果 JSON 路径，脚本会校验题集摘要、列出退步项并在有退步时返回非零。

## 题集

- pilot.json 为 20 道复现题，network.json 为 180 道网络题。其中第 101、111 条的短问分别和第 3、10 条相同，作为重复对照保存在 controls.json，不计入总分。system.json 末尾有对应编号的两道新题，加上前面的 800 道，共计 1,000 个不同问题。
- flows.cjs 生成 10 类各 20 个操作场景，共 1,260 步。一个场景的所有断言都满足才通过。单句多动作检查 open_panel 实际调用顺序，终端和文件场景检查模式、确认状态、命令输出和文件读回。三次打开同一个应用的文本不能代替实际窗口调用。
- general.json 为 30 类共 300 题，含 10 道带前文指代的问题、开放写作和两道超长输入。超长输入检验明确拒绝，不检验模型内容。
- 每个批次从相同离线镜像配置与独立工作盘副本启动。系统题大多五题一组，同组连续提问。cont 为 false 时使用工作台新对话并设英文输入；不清除工具注册表、任务和文件。操作场景重置对话，不回滚上一场景创建的文件。多题共享模板及会话，不能当成独立随机样本。

## 本地复跑

需要本机 Windows PowerShell 7、Node.js、VMware Workstation、项目的 Rust 工具链和离线依赖、来宾模型盘以及已有测试夹具。根目录的 Git 源码不含这些大文件。prepare.ps1 依赖本工作区的参考虚拟机目录（默认 desktop-c/dist/interrupt-vm-1215，含 test.vmx 和隔离测试用的 service.vmdk、service-flat.vmdk），以及从当前版本构建的 aios-boot.efi 和 dist/qwen-model/。请使用专用夹具，不要接入个人文件或日常工作盘。测试会在自己的工作盘上真实创建文件。

1. 在 desktop-c/tests/dialog_suite 中执行 ./prepare.ps1。已有 dist/qa1500 时为保留证据会停止，应在干净的工作副本运行。
2. 对 pilot、network、system、flows、general 分别执行 ./build.ps1 -Batch 批次名。构建使用同一份临时工作台，按顺序执行。每批输出一个独立的 qa.vmx，均使用同一份非持久化模型盘副本。
3. 用 VMware 逐个启动 desktop-c/dist/qa1500/批次名/qa.vmx，等对应 guest.log 最后一行出现 stage=88 count=1 value=0，关闭该测试实例后再启动下一批。不要混用系统日常镜像。
4. node read.cjs system 可查看最近几个结果，node score.cjs 汇总分组。node export.cjs 会在根目录 output/qa1500-20261215 下生成离线报告。node export.cjs --final 另检查各批完成标记、条数、启动日志和复核状态。测试记录与序列化日志应妥善保管，原文可能包含测试环境里的文件名。

## 判定限制

生成受限、输入输出不匹配、提示原文泄漏、误打开面板或切换输入法以及明确不符的硬件信息都不能通过。系统题中的 key 仅辅助筛选，词语命中不能直接判对。依赖操作目标、实际状态与上下文判断的条目保存在 checked.json，以问题、回答、面板、输入法和期望的摘要绑定。checked.json 记录本次人工式逐项语义复核，由 AI 助手判读，不是独立人类标注。若输出或测试配置改变，应重新复核，不可照搬本次判断。改动前工作台对硬件的固定摘要含 VNNI 字样，实测 CPU 的两项 VNNI 标志均为零，本次保守计为未通过。脚本仅适用于这里的测试环境。

在通用题中，规范化匹配会忽略部分句尾标点、大小写与 Markdown 强调符号，另核对明确要求的格式。每题原始输出可复查。问法变体、错误触发操作导致的同组后续环境改变、生成长度和输入字节限制都会影响结果。报告衡量的是整套工作台能否交付可用结果，不能独立衡量 Qwen 权重本身的准确率。

## 全系统入口和跨应用操作

本次 [单步集](holdout-005.json) 包含 800 条输入，[跨入口集](holdout-006.json) 包含 400 条组合。连同 [已知操作](holdout-003.json) 和 [随机操作](holdout-004.json)，新增 800 个单步和 700 个多步用例。按动作序列和指令区分，不表示存在 800 个不同的系统功能。单步里的别名、问法、路径参数、预期拒绝和边界检查单独计分。每个多步用例含 4 或 5 步，只有所有步骤都符合预期才能通过。

在 desktop-c 下执行 `node tests/dialog_suite/entry-matrix.cjs` 可核对已冻结的 005、006 两份文件，脚本不会覆盖已存在的文件。新的里程碑仍须另行生成新随机集，001 到当前最大编号的扩展集全部复测。所有含 steps 的题集使用 flow 开头的新批次名。保留每一份清单指向的结果文件。

- `setup` 为场景首步的起始条件，chat、desktop、terminal 和 panel1 到 panel7 分别代表工作台、桌面、终端和对应编号的窗口。夹具在首步前取消上个测试遗留的未批准草稿并整理窗口。仪器在 stage=90 记录实际起点，后续步骤不重置窗口。新对话不清空服务盘。
- `@click x y` 经工作台指针处理函数发送按下和抬起，使用 1024×768 的绝对坐标。`@up`、`@down` 为 Ctrl 与方向键，普通文本整行送入编辑器。stage=91 记录确认框路径。测试检查程序状态，不能代替屏幕像素、物理输入或真实麦克风测试。
- 路径在本地工作区内解析，根目录为 `/`。图形工作台与终端共用当前目录。输入“创建一个文件夹”后需要按 Ctrl+A 或点击创建，Ctrl+X 或 Esc 放弃。空目录在原有路径存储中占一个槽位，工作区共 8 个槽位。文件路径上限 32 个 UTF-8 字节，目录路径含开头的斜杠最长 30 字节，另留两字节存放内部标记。测试按批次使用相同初始磁盘；第三、六批涉及同批前序步骤留下的文件。
- 旧的 comparison.cjs 是历史四轮专用查看器。新版本运行 `node tests/dialog_suite/matrix-report.cjs $previousManifest $currentManifest` 读取完整清单，在新清单旁写出 index.html、gate-all.json 和问题汇总。按题号、组别、结果或信号筛选，题号前可带 #。首次题与上轮可比较的题分开展示，未通过的项目保留原判和原答。

### 每轮复测清单

准备新环境后，执行 `node tests/dialog_suite/replay.cjs` 生成各批输入，参数示例见上方。扩展集按各自完整的 ID 区间生成。先完成真实运行和语义复核，再调用 full-replay.cjs 与 extension.cjs。不得把旧日志作为新运行的新输出。

```powershell
node tests/dialog_suite/all-sets.cjs $previousManifest $currentManifest
node tests/dialog_suite/matrix-report.cjs $previousManifest $currentManifest
node tests/dialog_suite/operations.test.cjs $previousManifest $currentManifest
```

最后一条命令用已完成的真实记录验证缺测、日志重复、状态不符和无新增随机集时能否被检测到。不得忽略其他命令的非零退出码。
