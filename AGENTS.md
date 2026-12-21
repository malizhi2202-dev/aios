# AIOS 工作区协作约定

本仓库维护面向 x86_64 UEFI 的 Rust 操作系统。内核和工作台在 `desktop-c/`，推理引擎在 `aios-inference/`。下面的路径均相对仓库根目录，命令的工作目录另有标明时按其说明执行。

## 开始工作

- 接手开发时先看 `git status --short` 和相关差异，包括未跟踪文件。保留用户和其他模型的有效改动。读 [断点](AIOS-CHECKPOINT.md) 的相关任务、[里程碑](AIOS-MILESTONES.md) 和 [测试规范](AIOS-TESTING.md)，按实际产物核实进度。
- 按任务选择下面的 Skill。只问进度、整理文档或设计题集时，按请求范围工作，无需启动来宾。

| 任务 | 项目 Skill |
| --- | --- |
| 接手其他模型的改动、恢复中断工作 | [aios-project-resume](.agents/skills/aios-project-resume/SKILL.md) |
| 复现系统问答、意图识别、生成与中断问题 | [aios-debug](.agents/skills/aios-debug/SKILL.md) |
| 构建测试盘、隔离运行 VMware 和读串口 | [aios-vmware](.agents/skills/aios-vmware/SKILL.md) |
| 全量复测、逐题对比和排查退步 | [aios-regression](.agents/skills/aios-regression/SKILL.md) |
| 新增测试题、场景和独立评测 | [aios-dataset](.agents/skills/aios-dataset/SKILL.md) |
| 核对验收证据、记录里程碑和下一步 | [aios-milestone](.agents/skills/aios-milestone/SKILL.md) |
| 对比模型推理质量和性能 | [aios-inference](.agents/skills/aios-inference/SKILL.md) |
| 打包、核验、安装或回滚镜像 | [aios-release](.agents/skills/aios-release/SKILL.md) |

## 自研通用推理引擎

新引擎在 [aios-inference-lab/](aios-inference-lab/README.md) 开发，面向 4B、0.6B、35B 和其他兼容模型。共用能力放在通用层，分词、结构、量化、设备和调度按模型适配。原 CPU、CUDA 和 CUDA＋CPU 程序随 `refs/heads/dev` 冻结，纯 CPU 标签 `cpu-resident-20261220`（`dc99050`）保留。新引擎完全不依赖 CUDA、cuDNN、cuBLAS、TensorRT、第三方推理框架、计算内核或加速库。允许系统原生接口、硬件驱动、DirectX 12、HLSL 和 CPU 原生指令。涉及 Qwen4-35B-A3B 时再读 [35B 目标与验收标准](docs/AIOS-Qwen4-35B-goals.md)，按全 Q8、Q8＋Q4 混合精度、全 Q4 的顺序分组串行测试。

## 实验先查后跑

- 调整算法、开启优化或回答历史问题前，先查[实验台账](docs/benchmark/EXPERIMENTS.md)和对应模块的历史断点。从仓库根运行 `node tools/experiments.cjs 4B CPU` 或 `node tools/experiments.cjs --history 关键词`。核对版本、环境、开关、负载和统计口径。相同问题优先引用已有证据。复测要写明改变了什么或要验证什么，照常执行必要的回归。
- 每次实验都要在仓库落档，包括单开关、组合、微基准、失败、中断、负收益和回退。按台账模板追加记录，保存实际生效的配置、命令和原始证据，标明是否合入及下次复用条件。两个项目串行运行，项目内部按目标并发。交付前执行 `node tools/experiments.cjs --check` 并更新断点。聊天记录和临时输出目录不能作为唯一证据。

## 验收与交付

- 修改前保留原失败证据，修复后重跑原用例和相关测试。涉及来宾实际行为的验收要在独立 VMware 来宾实测。注明输入方式和未覆盖范围，不能用批量输入证明物理键盘、输入法组词或语音链路正常。
- 每个里程碑候选版重跑固定集和所有已有扩展集。按题号对照上版，列出新增失败、已修复和遗留问题。漏测或有新增退步时不能通过回归检查。总分上升不能抵消退步。
- 每个里程碑都在候选代码冻结后生成新的随机操作集，记录种子和完整步骤，首次成绩单列，之后永久加入回归。按[题集说明](desktop-c/tests/dialog_suite/README.md)运行 generate-operations.cjs 和 all-sets.cjs，旧题、历次随机题和本轮新题缺一不可。保留原题、预期和失败证据。禁止按题号或题面背答案、删除失败用例或放宽判定来提高分数。
- 系统状态依据来宾实际可读数据。无法读取时说明限制。没有证据的项目如实记为未测或受阻。完成可验证的开发节点后，在断点中记录版本、命令、日志、结果、未覆盖项和下一步。
- 保护 Ubuntu、日用 AIOS、用户数据和既有测试证据。测试仅操作本次专用实例。打包、安装、删除旧镜像和远程推送分别按用户授权范围执行。
