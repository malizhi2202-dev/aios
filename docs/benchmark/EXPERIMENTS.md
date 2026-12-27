# AIOS 实验决策台账

先找相同问题的结论，再看是否需要复测。这里保存决策及其依据，原始数据继续留在各轮目录。[项目断点](../../AIOS-CHECKPOINT.md)记录其他系统任务的进展。新增实验按[记录模板](EXPERIMENT-TEMPLATE.md)追加，旧结论有变化时注明取代哪一项。

```powershell
node tools/experiments.cjs 4B CPU 预测
node tools/experiments.cjs 0.6B TILE_MODE
node tools/experiments.cjs 已采用
node tools/experiments.cjs 回退 不采用 未复现 失败 中断
node tools/experiments.cjs DDR
node tools/experiments.cjs --history VMware 串口
node tools/experiments.cjs --check
```

## 接手时先看这里

截至 2026-12-18，工作区基于 dev `354721f`。早期版本有当时独立的构建与负载。0001–0011 是 12 月 16 日，0012–0025 和四项固定回归是 12 月 17 日的研究记录。0026 的 35B 原型在此提交之后。这里的“已采用”限定于写明的实现和入口，不代表已发布或来宾已启用。实验脚本中的开关只对相应构建有效。

| 当前要做的事 | 可以复用什么 | 不能据此推断什么 |
| --- | --- | --- |
| 自研 Lab 35B 全 Q8 | [固定历史参照](qwen4-q8-reference.md)采用 0097 默认组合 18.92/23.05/26.78/27.88，0098 八路另记 28.98。运行 `node tools/qwen4-q8-reference.cjs` 可复核 | [0101 剥离记录](inference-sets/records/0101-q8-strip/README.md)取代 0098–0100 的旧开关说明。单路及首字延迟仍待查，不拼接不同配置 |
| 4B CPU 常规推理 | [五项复核](../../tools/sky-diagnosis/README.md)和 [v44](../AIOS-Qwen-v44.md)。线程池、按批分核、VNNI、16 行重排、推测解码有生效日志。8 路满载保留短输入提前完成 | 27.199 是一次固定题历史值，多次复测约 22。不能将单个开关归因为全部收益 |
| 4B CPU 并发研究 | [0024 分层选核](../../tools/cpu-route/README.md)是 0025 继续保留的 A 方案。没有分层校准表时可看 B。高并发优先查 0022–0025 | 64 路、隐藏状态预测、分派表都来自独立实验副本。不能只给常规引擎设变量就声称生效 |
| 0.6B CPU | [0025 通用程序](../../tools/cpu-tiles/transfer.rs)实测 197 个矩阵重排，按形状选核在高并发有收益 | 没有移植 4B 预测链。低并发未触发新分派。未单独测 0.6B 的 DDR 争用 |
| Packed / Tensor GPU | [固定题逐项对照](../AIOS-Qwen-host-tuning-20261216.md)看输出层、设备 KV，[0001–0008](../AIOS-Qwen-workloads-20261216.md)看模板和调度 | CPU 与 GPU 的数值路径和精度可能不同。冷请求、重复命中、单路、并发总吞吐必须分开 |
| 35B CPU | [0041 统一默认分层策略](inference-sets/records/0041-cpu-q8-vnni/README.md)（已结项）：8 线程 88 槽，默认 VNNI Q16 + 按并发度自适应 MTP + 公共前缀 + 全权重共享；未显式配置时 1/2/4 路保持全 Q8_0 无损（10.89 / 12.21 / 13.93 t/s，单路首字 2.65 s），8 路自动切部分 Q4 混合精度+独立补偿缓存（17.14 t/s，P95 799 ms） | 全 Q8_0 在 32 GB 双通道 DDR5 已逼近带宽与换页上限，Q8_0 调优结项；进一步提速需转全 Q4 常驻或 GPU 混合 |
| 35B CPU 自动调度 | [0032 条件命中率、延迟和多位置专家复用](inference-sets/records/0032-cpu-latency/README.md) 在 AIOS_CPU_AUTO=1 下实验保留，延迟软目标 240 ms | 同题 9.652 → 10.185 t/s，P95 略升。重启后固定长题退步，需复核策略保持时间 |
| 35B CPU 策略复评和稀疏性 | [0033 快速复评](inference-sets/records/0033-cpu-switch/README.md) 9.898 → 10.253 t/s。[专家权重扫描和降维](inference-sets/records/0033-cpu-sparse/README.md) 见 160 组输入与全量 Q8 统计 | 路由专家无全零行列。按列保留所有通道在单专家微基准快 4–6%，未替换推理内核 |
| 35B CPU 列布局 | [0034 两轮整机对照](inference-sets/records/0034-cpu-columns/README.md) 显式指定 AIOS_CPU_DOWN_COLUMNS，合并 10.328 → 10.903 t/s，新增缓存 11.25 GiB | 正反序分别 +10.54% 和 +0.63%，自动重启长题 −7.93%，固定长题 −1.21%，保留原默认 |
| 35B 关闭前缀的权重共享 | [0038](inference-sets/records/0038-cpu-weight-share/README.md) 全 Q8 八路分路 11.39、仅 FFN 10.95、合用词表 12.68 t/s，合用 +11.25% | waves 默认 all，FFN 单独未证明八路提速 |
| 35B 按层回退与并发 | [0037](inference-sets/records/0037-cpu-waves/README.md) 满载 8 路 Q8 12.24、混合 13.76 t/s，质量有退步 | 可选残差缓存。单路两轮 Q8 更快 |
| 35B CPU 导引混合精度生成 | [0036 整模型实测](inference-sets/records/0036-cpu-guided/README.md) 全 Q8 10.120、固定 10.475、导引 10.324 t/s，封闭题严格通过 8、8、6 题 | 仅显式行布局，质量有退步，保持默认 Q8 |
| 35B CPU 混合布局和通道精度 | [0035 对照](inference-sets/records/0035-cpu-hybrid/README.md) 选行列布局 9.768 → 10.072 t/s，长题略退步。真实专家核 Q8/Q4 对半，载荷减少 23.50%，输出相对 L2 8.15% | 仅布局可选接入解码。小型导引跳行和低精度仍限离线实验，未测全模型质量 |
| 确认带宽瓶颈 | [POWER](../../tools/sky-power/README.md)已做连续读和额外读取干扰试验 | 47 GB/s 是读循环的有效速度。没有内存控制器读写计数，不能换算推理物理带宽利用率 |

### 开关如何确认

- 4B 五项的[历史启动脚本](../../tools/sky-diagnosis/five.ps1)在子进程中设 `AIOS_CPU_THREADS=12`、`AIOS_CPU_REPACK=1`、`AIOS_CPU_FORECAST=3`、`AIOS_PINNED=1`，移除 `AIOS_CPU_AVX2_ONLY`、`AIOS_CPU_NO_PIN` 和 `HEAD_MODE`。不同模块对变量存在与设为 0 的判断不同。核对日志中的 `cpu_threads=12`、`small_batch_cap=8`、`caller_pinned=true`、`repacked_isa=avx512vnni`、`repacked_bytes=2545867520`、`cpu_forecast=3` 以及 GPU 活动。五项包含运行时自动选择的路径。
- [0025 启动配置](../../tools/cpu-tiles/run.cjs)和[执行顺序](../../tools/cpu-tiles/plan.cjs)区分 main、route 和 tiles 三个程序。A 用 route 程序及 `ROUTE_MAP`，tiles 用 `TILE_MODE=off/att/ffn/shape/learn/share/joint`，分别表示关闭新分派、仅注意力、仅 FFN、形状 B、在线 C、强制共享和可选共享。0.6B 只跑其中五档。核对 [4B 构建](inference-sets/records/0025-cpu-tiles/fresh/frozen.txt)、[0.6B 构建](inference-sets/records/0025-cpu-tiles/transfer/frozen.txt)和各档 .err 里的实际分派。
- 不看最高值选默认。0001–0008 为混合批次统计，0025 为含输入、补位和收尾的全程总吞吐，0026 为排除首 token 的解码速度。单位为 token/s，另标单位的除外。同精度对照还要确认输出 ID 和停止原因。两项目串行，各自内部按标注并发运行。历史复核只读日志，不自动启动模型。

## 决策明细

查询时多个决定取并集，其余关键词必须同时命中。例如 `4B CPU 回退 不采用` 只看该模型 CPU 路径放弃的方案。编号链接到证据。状态记录当时的决定。“实验保留”只允许按原实验范围复用。“不采用”涵盖效果不足、额外成本和证据不足。原因栏把观测与推断分开，缺乏证据时不归因。按编号或关键词搜索，表中方法名可以直接定位报告。

### 研究轮次与固定题回归

| 编号与证据 | 模型与路径 | 算法与配置 | 决定 | 实测与理由 | 复用条件或再试前提 |
| --- | --- | --- | --- | --- | --- |
| [0098-BATCH](inference-sets/records/0098-q8-layout/latency.md) | Lab 35B 全 Q8 | 逐批拆分两路生成开销，复核双缓冲与三项组合的退步来源 | 诊断 | 两路组合净增 1210 ms，单请求收尾占 76.18%，单开双缓冲波动主要在冷等 | 先测收尾共享并行开关，不改默认 |
| [0099-CHECK](inference-sets/records/0099-q8-tail/README.md) | Lab 35B 全 Q8 | 构建、单测与历史整批逐词元回归 | 诊断 | 135 通过 6 忽略，新题 612、历史 132 次，扣除参考后 710 次逐词元匹配 | 全 Q8，保留原 CPU 和 CUDA 冻结 |
| [0099-STEP](inference-sets/records/0099-q8-tail/README.md) | Lab 35B 全 Q8 | 逐步计时与四路首批初始化及冷读复核 | 已采用 | 启用后每步时长分项可与整批核对，四路热等两轮均增，首批总时长一增一减 | 按需启用，默认关闭，复查冷读波动 |
| [0099-SHARE](inference-sets/records/0099-q8-tail/README.md) | Lab 35B 全 Q8 | 两路收尾仅对 1–2 验证行暂停共享并行 | 实验保留 | 新题 18.78→18.27，−2.73%，旧题 21.60→22.04 但收尾多 3.23 ms | 仅手动 auto，强开和验证行为不变 |
| [0099-CAP](inference-sets/records/0099-q8-tail/README.md) | Lab 35B 全 Q8 | 两路收尾仅收窄 CPU 投影分片到最多 8 个 | 实验保留 | 新题 18.78→18.69，−0.48%，投影少 35.85 ms、收尾多 238.86 ms | 默认不限制，控制冷等后再测 |
| [0099-MIX](inference-sets/records/0099-q8-tail/README.md) | Lab 35B 全 Q8 | 两路收尾暂停共享并行并限制投影分片 | 不采用 | 两项合用 18.78→18.27，−2.72%，收尾多 255.08 ms | 未采用组合默认，保留独立实验开关 |
| [0099-WAVE](inference-sets/records/0099-q8-tail/README.md) | Lab 35B 全 Q8 | K39 与 K42 收尾策略跨路数复核 | 诊断 | 两路 K39→K42 18.32→18.78，四路 21.73→22.93，首字 P95 6.85→7.12 秒 | 单、四、八路新逻辑没有触发，不计为收尾提速 |
| [0100-TRACE](inference-sets/records/0100-q8-slots/README.md) | Lab 35B 全 Q8 | 按 0099、0098 两路旧题采集 K42 CPU 专家路由并逐批回放 | 诊断 | 采集两套各 32 条旧题，9200 和 8680 个层事件，96 与 104 槽逐批一致 | 仅校准和复核，不计提速 |
| [0100-PLAN](inference-sets/records/0100-q8-slots/README.md) | Lab 35B 全 Q8 | 固定 4160 槽按层精确回放 LRU 并动态规划分配容量 | 实验保留 | 生成未命中校准 4444→4041，独立回放 3286→3139 | 每层 80–128，优先生成读量，独立验证后显式使用 |
| [0100-TEST](inference-sets/records/0100-q8-slots/README.md) | Lab 35B 全 Q8 | 自研 Lab 容量配置、单测及历史输入输出复核 | 已采用 | Rust 136 通过 6 忽略、JS 3 通过，峰值槽数和历史 16 批读量全部匹配 | 仅显式提供计划，校验总额与格式，默认不变 |
| [0100-AB](inference-sets/records/0100-q8-slots/README.md) | Lab 35B 全 Q8 | 独立新题正反顺序比较均分与按路由分配 | 实验保留 | 新题 1/2/4/8 路 +2.01%/+2.50%/+2.40%/−3.74%，旧题两路 −4.09% | 单路长答也回退，八路未过，默认均分 |
| [0101-WAVE](inference-sets/records/0101-q8-strip/README.md) | Lab 35B 全 Q8 | 0098 按实际并发隔离共享与双缓冲 | 回退 | 两路 16 批、四路 8 批拦截，八路保留，96 条与 0098 一致 | 仅隔离负收益范围，不能由单轮推断提速 |
| [0101-TAIL](inference-sets/records/0101-q8-strip/README.md) | Lab 35B 全 Q8 | 0099 移除收尾暂停共享和 CPU 投影限线程 | 回退 | 移除 0099 两项策略，32 条与历史一致，150 步均无限制 | 保留计时。旧参数拒绝启动 |
| [0101-LRU](inference-sets/records/0101-q8-strip/README.md) | Lab 35B 全 Q8 | 0100 移除按层 LRU 配额入口 | 回退 | 恢复均分，0100 八路 32 条一致，按层计划已拒绝 | 仅保留离线回放。Rust 135 项、JS 3 项通过，Rust 6 忽略 |
| [0101-AB](inference-sets/records/0101-q8-strip/README.md) | Lab 35B 全 Q8 | 0100 与剥离版同参数对照 | 诊断 | 520 次一致，1/2/4/8 路 −2.44%/+4.89%/+2.87%/+3.86% | 单路及 1/2/4 路首字 P95 回退，四路方向不一，未通过整组验收 |
| [0101-REF](inference-sets/records/0101-q8-strip/README.md) | Lab 35B 全 Q8 | 剥离版按 0097 原题和原自动入口复核 | 诊断 | 130 条一致，K39/108 槽，16.42/20.62/23.22/26.17，生成未命中和 MTP 接受数与 0097 一致 | 各一轮仍低于历史，未获 0097 原二进制同场对照 |
| [0101-IO](inference-sets/records/0101-q8-strip/README.md) | Lab 35B 全 Q8 | 单路两轮均降后，独立反向起跑复核冷读等待 | 诊断 | 68 次一致，17.554→17.338（−1.23%），冷等 4.835→4.887 ms/词元 | 三对单路均降，保留原证据，具体来源未定 |
| [0101-C1](inference-sets/records/0101-q8-strip/confirm/README.md) | Lab 35B 全 Q8 | 0101 原单路失败复核，K39 双方均关闭实验开关 | 诊断 | 136 条输出一致，17.319→17.348（+0.16%），两对一降一升 | 同题五对合并 −1.20%，四对下降，单路未过 |
| [0101-C24](inference-sets/records/0101-q8-strip/confirm/README.md) | Lab 35B 全 Q8 | 0098 原两路、四路旧版启用组合与新版拦截复核 | 诊断 | 256 条一致，两路 21.30→20.92（−1.76%），四路 26.15→25.30（−3.23%） | 两路方向相反，四路两轮都降，另做同程序归因 |
| [0101-C8](inference-sets/records/0101-q8-strip/confirm/README.md) | Lab 35B 全 Q8 | 0098 原八路保留组合，复核冷读融合与输出 | 诊断 | 128 条一致，27.13→27.95（+3.02%），每轮实际交换 4140 次 | 两轮方向相反，未超过 0098 的 28.98 |
| [0101-C4ISO](inference-sets/records/0101-q8-strip/confirm/README.md) | Lab 35B 全 Q8 | 0098 四路原题，用 0100 单一程序固定 K42，单独核对共享和双缓冲组合 | 诊断 | 128 条一致，关闭 24.36→23.70（−2.71%），两对都慢，首字 P95 7.86→8.20 秒 | 同程序未见关闭获益，撤销四路硬拦截 |
| [0101-C4FIX](inference-sets/records/0101-q8-strip/confirm/README.md) | Lab 35B 全 Q8 | 撤销四路硬拦截，保持两路保护和原默认 | 已采用 | 160 次一致，四路 23.66→25.03（+5.81%），两路 16 批仍拦截，Rust 135 过、6 忽略 | 仅恢复四路手动组合，首字中位升至 3.16 秒，整组未过 |
| [20261222-RESTORE97](records/lab-q8-restore-0097-0098/README.md) | Lab 35B 全 Q8 | 还原 0097 历史源码和原题入口 | 诊断 | 5 个登记源码摘要均匹配，未登记部分按 0098 反向重建。首轮 130 条输出一致，单路 104 槽为 16.19 | 首次缺主干尺寸校验，已修正。原始二进制未取回 |
| [20261222-RESTORE98](records/lab-q8-restore-0097-0098/README.md) | Lab 35B 全 Q8 | 还原 0098 历史源码和原题入口 | 诊断 | 33 个源码和构建摘要匹配，130 条原题一致，16.60/21.06/22.69/26.85 | 手工 K42 和 104 槽。八路未复现 28.98 |
| [20261222-RESTORECLI](records/lab-q8-restore-0097-0098/README.md) | Lab 35B 全 Q8 | 历史入口、解包与自动选槽复核 | 已采用 | 两份源码归档各 36 个文件解包一致，两入口各 4 条一致，0097 单路 108 槽 34 条一致，17.47 | 仅独立历史入口，不替换当前引擎或历史分数 |
| [20261222-Q8AUDIT-FILES](records/lab-q8-restore-0097-0098/review/README.md) | Lab 35B 全 Q8 | 逐文件核对两版源码、共享模块和 Q8 量化权重实体 | 诊断 | 716+21 个量化文件、两份准备树与两版 DLL 内的 4+5 个着色器检查通过 | 0097 原清单仅 5 项，100 个候选文件未命中原版 EXE 或 DLL |
| [20261222-Q8AUDIT-PATH](records/lab-q8-restore-0097-0098/review/README.md) | Lab 35B 全 Q8 | 0097/0098 全档历史运行计数、耗时与恢复日志对照 | 诊断 | 上轮同容量八档逐批非计时字段一致。本轮 0097 单/双/四路均为 104 槽，单路未命中多 540 次 | 核查实际槽位和冷读等待，不把单轮波动当作代码回退 |
| [20261222-Q8AUDIT-ENTRY](records/lab-q8-restore-0097-0098/review/README.md) | Lab 35B 全 Q8 | 历史命令入口请求分组与实际线程、冷读策略回归 | 已采用 | 原入口八路实为 32 批单路，修复后 4 批八路，原命令 17.45→26.20，显式回放 26.34。292 次请求通过 | 仅历史入口增加按原分组回放，上轮专用脚本无此问题，历史 28.98 未复现 |
| [20261222-Q8COLD](records/lab-q8-restore-0097-0098/cold/README.md) | Lab 35B 全 Q8 | 0098 原题固定 K42、104 槽，拆分等待、融合计算和结果回收 | 诊断 | 258 次请求一致，四/八路两轮读取分别占冷专家等待的 98.34% 和 90.93% | 仅诊断副本，未合入。0097 四路历史差距中读尾部只占 21.8% |
| [20261222-Q8PLE](records/lab-q8-restore-0097-0098/cold/README.md) | Lab 35B 全 Q8 | 0098 原版重编译程序单路复查 PLE 查表、读取与投影 | 未测 | 按用户要求切换到单独运行 0097，未启动补测 | 原 0098 记录仅有 PLE 总耗时 |
| [20261222-Q8SOLO97](records/lab-q8-restore-0097-0098/solo97/README.md) | Lab 35B 全 Q8 | 恢复默认 Lab 至 0097 及 1/2/4/8 路回放 | 历史版本 | 已恢复工作区 0097。原题 130 次一致，104 槽 14.99/18.99/19.03，八路 108 槽 22.18 | 按用户选择切回，保留切换前归档，原始二进制和历史速度未恢复 |
| [20261222-97RECHECK](records/lab-q8-restore-0097-0098/solo97/README.md) | Lab 35B 全 Q8 | 0097 取消外部采样和中间启动器，4/2/1 路逆序容量复核，单路加 PLE 明细计时 | 诊断 | 108 槽 98 次一致，4/2/1 路 20.07/18.85/16.43。三档未命中与历史相同，单路查表 1.31 ms/token | 无外部采样，单路含额外计时，不将波动算作算法收益 |
| [20261222-97VERIFY](records/lab-q8-restore-0097-0098/solo97/README.md) | Lab 35B 全 Q8 | 0097 Release 测试与 MTP、DX12 逐值检查 | 诊断 | Release 132 通过、6 忽略，MTP 与 DX12 四题各一轮共 8 次通过，两个队列逐值核对 | 不计入吞吐，未测其它精度 |
| [0102-97MIX](inference-sets/records/0102-replay97/README.md) | Lab 35B 全 Q8 | 0097 新题单路与动态 1/2/4/8 路混合回放 | 诊断 | 32 对输出和停止一致，108 槽，单路 15.02，动态 18.85，批次首字 P95 从 2.67 到 10.13 秒 | 第 14 号方向答错、第 24 号有围栏，不能当成质量通过 |
| [0102-ASK97](inference-sets/records/0102-replay97/README.md) | Lab 35B 全 Q8 | 0097 程序单次问答入口冒烟，复用新集第 1 号请求 | 诊断 | 单次问答返回铜，同题单路与混合结果相符 | 仅旧文本入口冒烟，不计速度 |
| [20261222-97FILES](records/lab-q8-restore-0097-0098/integrity97/README.md) | Lab 35B 全 Q8 | 核对 0097 实际依赖、清理时间线与原始分片、量化权重、程序摘要 | 诊断 | 792 个文件摘要匹配，含全部 33 个源分片与 737 个量化文件。高分在清理后，108 槽四档未命中与历史相同 | 四路单次冷专家读 2.80→4.20 ms，原版二进制差异与运行环境尚未隔离，无需重建旧缓存 |
| [20261222-97READ](records/lab-0097-read/README.md) | Lab 35B 全 Q8 | 0097 同步读与原生分段并发读，固定 1/2/4 组实际权重 | 不采用 | 2/4 组并行时二分读取平均比原版多耗时 27%/24%，更细分段更慢 | 仅保留离线探针 |
| [20261222-97PLE](records/lab-0097-read/README.md) | Lab 35B 全 Q8 | 对比 PLE 表的按需访问方式 | 不采用 | 单路每词元查表 2.421→0.097 ms，反序 0.118→0.152 ms | 系统文件缓存不同，未进工作区 |
| [0103-Q8-READ](inference-sets/records/0103-q8-read/README.md) | Lab 35B 全 Q8 | 0097 单独验证 PLE 16 行并行读取，1/2/4/8 路 ABBA | 不采用 | 单路合并 15.23→15.02，−1.34%，128 条一致。两路只跑对照 17.07 | 中止后续候选，4/8 路未测 |
| [0318-FREEZE](inference-sets/records/0318-v2-q4-sustained-assist/RELEASE.md) | Lab V2 35B 全 Q4 | INT16 独立长答配置 2，五档正反验收 | 已采用 | 53.54 / 69.62 / 89.07 / 111.35 / 127.31，超过本版 40/60/80/100/120。640 份一致 | 限定独立长答，严格 4/5，新题 3/4。node tools/restore-0318.cjs --verify |
| [0103-97-ORIG](inference-sets/records/0103-q8-read/README.md) | Lab 35B 全 Q8 | 退出候选后复查 0097 原单路 34 题及原自动策略，按实际槽位核对 | 未测 | 0097 活动程序与上次恢复摘要相符，用户改为恢复下午版本 | 取消原题复测 |
| [20261222-RESTORE101](records/lab-restore-0101/README.md) | Lab 35B 全 Q8 | 按用户要求恢复 17:36 的 0101-C4FIX 原件，核对源码及产物 | 诊断 | 下午版 37 项全部一致。用户随后明确指定 0098 mix，停止 0101 复测 | 0101 原件和 0097 副本均保留 |
| [20261222-ACTIVE98](records/lab-restore-0098-active/README.md) | Lab 35B 全 Q8 | 按用户给出的 18.88/20.55/26.49/28.98 恢复 0098 mix 源码及构建，复查原参数 | 已采用 | 33 项原始文件匹配，重编版 130 条输出一致，16.293/20.005/24.913/28.689 | 原二进制未找回，速度未完全复现，按指定组合保留两路历史回退 |
| [20261222-98SELF](records/lab-restore-0098-active/selftest/README.md) | Lab 35B 全 Q8 | 0098 mix 工作区二次自测，按原题和同一配置串行回归 1/2/4/8 路 | 诊断 | 130 条全匹配，18.12/21.99/26.58/26.18 token/s，单路长答 17.53 | 同一重编程序再次回归，速度波动不计作算法提升 |
| [20261222-98VERIFY](records/lab-restore-0098-active/selftest/README.md) | Lab 35B 全 Q8 | 0098 四题独立复算，验证 DX12、共享专家与状态交换 | 诊断 | 4 题一致，DX12 校验 159,915,520 个值，共享专家 490 批、状态交换 1080 次 | 校验耗时未计入测速 |
| [20261222-98R8](records/lab-restore-0098-active/selftest/README.md) | Lab 35B 全 Q8 | 0098 八路从 28.69 降至 26.18 后，在同一程序独立复查一次 | 诊断 | 追加 32 题全匹配，26.68，首字 P95 15.30→9.52 秒。本次两遍八路合并 26.43 | 未复现 28.98，未改算法 |
| [20261222-98TAG](records/lab-restore-0098-active/release/README.md) | Lab 35B 全 Q8 | 固定 0098 mix 源码、实测程序与还原步骤，清理旧 Lab 副本 | 已采用 | 干净检出恢复 7 项文件，36 项、5 个着色器及二进制匹配，四题逐词元通过，四档自测复算一致 | lab-0098-mix-20261222，权重本地保留 |
| [LAB-Q8-REF](qwen4-q8-reference.md) | Lab 35B 全 Q8 | 固定 0097 默认组合和分档历史高分 | 已采用 | 原日志复算 18.92/23.05/26.78/27.88，0098 八路 28.98 | 同题对照和历史差距分列，不改写 0097 |
| [0098-TTFT](inference-sets/records/0098-q8-layout/latency.md) | Lab 35B 全 Q8 | 拆分四路首批与后续批首字耗时和冷读尾段 | 诊断 | 四路首字 P95 由首批决定，首轮冷专家计算 +651 ms，反序仅 +14 ms | 拆开冷算与等待，不删冷请求 |
| [0098-CHECK](inference-sets/records/0098-q8-layout/README.md) | Lab 35B 全 Q8 | 构建、边界和历史逐值校验 | 诊断 | 修复借用冲突、预算拒绝和接口模式后 133 测试通过 6 忽略，热点 89687040 值逐位一致 | 全 Q8 104 槽，历史四题诊断 |
| [0098-PACK](inference-sets/records/0098-q8-layout/README.md) | Lab 35B 全 Q8 | 热专家缩放值成对存储，同为 K39 | 实验保留 | K39 省 292.5 MiB，17.68→17.56，−0.67%，输出一致 | 紧凑布局用于增加槽数，同容量无稳定提速 |
| [0098-K42](inference-sets/records/0098-q8-layout/README.md) | Lab 35B 全 Q8 | 紧凑 K39→42，保留 128 MiB 余量 | 实验保留 | 紧凑 K39 的 17.56→K42 的 18.22，原布局 K39 为 17.68 | 按可用显存预算启用，未改默认 |
| [0098-SHARE](inference-sets/records/0098-q8-layout/README.md) | Lab 35B 全 Q8 | 无冷读的小批共享专家与 CPU 命中专家并行 | 实验保留 | 单路 17.68→17.57，−0.61%，长答升、短题降 | 单开不采用，另核对组合边际收益 |
| [0098-SWAP](inference-sets/records/0098-q8-layout/README.md) | Lab 35B 全 Q8 | 验证时保留旧递归状态并直接写新缓冲 | 实验保留 | 单路 17.68→18.02，快照 1.55→0.18 ms/token，反序单开回退 | 组合验证，保留显式开关 |
| [0098-MIX](inference-sets/records/0098-q8-layout/README.md) | Lab 35B 全 Q8 | 紧凑 K42、共享并行与状态双缓冲组合 | 实验保留 | 单路 17.68→18.88，+6.77%，正反分别 +10.06% 和 +3.47% | 104 槽，未过 20，保留手动 |
| [0098-WAVE](inference-sets/records/0098-q8-layout/README.md) | Lab 35B 全 Q8 | 1/2/4/8 路基线和组合正反复核 | 实验保留 | 1/2/4/8 路 18.88/20.55/26.49/28.98，792 请求一致，两路 −3.81% | 不全局启用，八路共享并行未触发 |
| [0098-PAIR](inference-sets/records/0098-q8-layout/README.md) | Lab 35B 全 Q8 | 同为紧凑 K42 加双缓冲，单独比较共享并行开关 | 实验保留 | 固定紧凑 K42 与双缓冲，单路 18.00→18.81，+4.51%，136 请求一致 | 单开不推荐，组合手动 |
| [0098-TWO](inference-sets/records/0098-q8-layout/README.md) | Lab 35B 全 Q8 | 两路退步后仅开状态双缓冲 | 不采用 | 两路原 K39 单开双缓冲 21.45→20.95，−2.35%，128 请求一致 | 保留原两路策略 |
| [0098-ENTRY](inference-sets/records/0098-q8-layout/README.md) | Lab 35B 全 Q8 | q8-auto 入口手动指定单路组合 | 诊断 | 4/4 逐词元一致，K42、104 槽、490 批共享并行、1080 次状态交换 | 手工入口已核对，不改全局默认 |
| [0097-MTP](inference-sets/records/0097-q8-mtp/README.md) | Lab 35B 全 Q8 | 四支合批与回填只算 KV | 已采用 | 单路 17.40→18.13，草稿 4.21→3.84 ms/token，接受数不变 | 常规 q8-auto 默认开，手动可关 |
| [0097-RAM](inference-sets/records/0097-q8-mtp/README.md) | Lab 35B 全 Q8 | 按可用物理内存决定专家槽上限，降低冷读搬运 | 已采用 | 96→108 槽单路 18.57，CPU 命中 91.79%→93.40%，冷读少 19.7% | 启动预算允许时扩槽，显式配置优先 |
| [0097-GPU](inference-sets/records/0097-q8-mtp/README.md) | Lab 35B 全 Q8 | 固定显存预算内合并共享专家与热点 GPU 批 | 实验保留 | 独立 17.40→18.29，单轮冷读 9071→9247，组合增益不稳定 | 固定 K39 下显式启用，默认关 |
| [0097-MIX](inference-sets/records/0097-q8-mtp/README.md) | Lab 35B 全 Q8 | MTP、内存预算和 CPU/GPU 重叠联合复核 | 实验保留 | ABBA 1/2/4/8 路 18.64/22.21/26.63/27.62，22 轮 724 请求一致 | MTP 与扩槽自动，GPU 共享专家按需 |
| [0097-PAIR](inference-sets/records/0097-q8-mtp/README.md) | Lab 35B 全 Q8 | 同为 108 槽时分离共享专家与 MTP 的增量收益 | 已采用 | MTP 与扩槽 1/2/4/8 路 18.92/23.05/26.78/27.88，手动共享专家八路 27.76 | 额外 GPU 卸载未见稳定收益 |
| [0097-COST](inference-sets/records/0097-q8-mtp/bottlenecks.md) | Lab 35B 全 Q8 | 复算默认入口的生成耗时、MTP 验证宽度和权重流量 | 诊断 | 单路 52.858 ms/token，命中计算 12.11、混合与投影 18.42，达 20 还差 2.858 | 分开统计首字、生成与重叠等待 |
| [0097-CAP](inference-sets/records/0097-q8-mtp/bottlenecks.md) | Lab 35B 全 Q8 | 旧 K42 路由上回放 96、108、112 槽 LRU | 诊断 | 96 槽逐题吻合，108→112 生成未命中 7883→7434，冷读批次 4700→4497 | K42 离线，需复测当前负载和内存余量 |
| [0097-SLRU](inference-sets/records/0097-q8-mtp/bottlenecks.md) | Lab 35B 全 Q8 | 旧 K42 路由上按二次访问保护 54 或 81 槽 | 诊断 | 108 槽保护 54/81 个，生成未命中 7883/7858，后者 10 题增加 | 旧 K42 离线，暂不采用 |
| [0097-AGE](inference-sets/records/0097-q8-mtp/bottlenecks.md) | Lab 35B 全 Q8 | 旧 K42 路由上按近期访问次数选淘汰项 | 诊断 | 108 槽每 16/32/64 批衰减，生成未命中 7863/7733/7781，均有题增加 | 旧 K42 离线，暂不采用 |
| [0097-OPT](inference-sets/records/0097-q8-mtp/bottlenecks.md) | Lab 35B 全 Q8 | 旧 K42 路由上可见未来的离线参照 | 诊断 | 108 槽预知下次使用时生成未命中 4449，冷读批次 2897 | 含未来信息，不可部署 |
| [0097-PACK](inference-sets/records/0097-q8-mtp/bottlenecks.md) | Lab 35B 全 Q8 | 两块共用 32 位缩放字，离线验证无填充热点布局 | 诊断 | 8 份样本 12.75 MiB 逐字节一致，5,517 MiB 预算理论 K39→42 | 仅离线，需验证 DX12 与吞吐 |
| [0097-AUTO](inference-sets/records/0097-q8-mtp/README.md) | Lab 35B 全 Q8 | 在 q8-auto 调度入口自动选取已验证组合并保留手工覆盖 | 已采用 | 260 次自动与 32 次手工覆盖逐词元一致，八路自动选择 12 线程 | 常规全 Q8，保留显式覆盖 |
| [0096-REVERT](inference-sets/records/0096-dflash2/rollback.md) | Lab 35B | 全 Q8 撤销 DFlash2 运行路径，原题复核 MTP | 回退 | 130/130 与原 MTP 一致，1/2/4/8 路 17.02/19.52/21.30/22.78 token/s | 恢复 0095 运行逻辑 |
| [0096-FWD](inference-sets/records/0096-dflash2/README.md) | Lab 35B | 全 Q8 主模型，DFlash2 五层 BF16 草稿与主模型特征 KV | 回退 | 4 块 65536 标量，向量与标量投影的输出相对 L2 最大 2.25e−6，历史 4 题一致 | 运行代码已移除，原探针独立保留 |
| [0096-EXIT](inference-sets/records/0096-dflash2/README.md) | Lab 35B | 全 Q8 单路 DFlash2 首次对照 | 中断 | flash1 写全 34 题，未获退出状态，输出与 base1 一致 | 整对排除，保留日志，原题另跑两轮 |
| [0096-PATH](inference-sets/records/0096-dflash2/README.md) | Lab 35B | 全 Q8 单路，七位置并行提议、码本选择与前缀验证 | 回退 | 正反 34 题逐词元一致，MTP 16.336 → DFlash2 7.652 token/s，接受 792/4832 | 低接受率，撤销开关并恢复 MTP |
| [0096-WAVE](inference-sets/records/0096-dflash2/README.md) | Lab 35B | 全 Q8 多路 DFlash2 联合验证与跨请求隔离 | 回退 | 2/4/8 路共 384 请求一致，MTP 19.45/21.60/20.97 → 10.01/12.73/13.03 token/s | 撤销额外调度，恢复 MTP |
| [0095-TAPS](inference-sets/records/0095-q8-split/draft.md) | Lab 35B | 独立构建采集五层注意力入口，验证真实草稿输入投影 | 诊断 | 5 位置 × 2048 维离线投影，相对 L2 误差 9.49e−7，历史四题一致 | 未接入生成 |
| [0095-DRAFT](inference-sets/records/0095-q8-split/README.md) | Lab 35B | 专用并行草稿张量布局和本机剩余显存核对 | 诊断 | 完整权重 SHA-256 匹配，81 张量，753.71 MiB，融合配置单路估计最多 K33 | 未含暂存与对齐 |
| [0095-FUSE](inference-sets/records/0095-q8-split/README.md) | Lab 35B | 固定融合 QKV 与前 1536 行 Z，CPU 并行计算余下投影 | 实验保留 | 短题 +3.54%，长答 −4.01%，单路整体 −0.34%，八路 23.277→23.932，含首字 −3.04% | 保留手动开关，默认关闭 |
| [0095-AUTO](inference-sets/records/0095-q8-split/README.md) | Lab 35B | 按验证宽度和实测时延动态选择 Z 投影分工 | 不采用 | 自动按宽度切分 Z，单路整体 −3.12%，八路 −1.57%，输出一致 | 仅供诊断，默认关闭 |
| [0094-PAIR](inference-sets/records/0094-q8-pair/README.md) | Lab 35B | 单路双项合用关闭预取 | 不采用 | 单路全题 16.082→16.447，低于仅深度 16.624，反序无提升 | 不设为默认 |
| [0094-QUAD](inference-sets/records/0094-q8-pair/README.md) | Lab 35B | 单开四行复测 | 实验保留 | 单路全题 16.405，128 题回退 2.86% | 默认关 |
| [0094-DEPTH](inference-sets/records/0094-q8-pair/README.md) | Lab 35B | 单开深度复测 | 实验保留 | 单路全题 16.624，+3.37%，28/34 题快，反序未胜 | 默认关，扩大长答交错复验 |
| [0094-WIDE](inference-sets/records/0094-q8-pair/README.md) | Lab 35B | 八路组合实际生效范围和吞吐 | 不采用 | 仅四行生效，22.616→22.836，反序回退，步间隔 P95 571→595 ms | 不改八路档位 |
| [0093-QUAD](inference-sets/records/0093-q8-experts/README.md) | Lab 35B | 切换命中专家一至两位置四行投影并复用中间缓冲 | 实验保留 | 单路 15.553→16.993，八路 23.368→23.388，长答反序 −6.33% | 默认关，保留 verify |
| [0093-DEPTH](inference-sets/records/0093-q8-experts/README.md) | Lab 35B | 按确认前缀及每个有效词元成本调整单路草稿深度 | 实验保留 | 单路 15.553→16.532，历史长答 15.241→15.920，两轮均快 | 默认关，手动深度优先，扩大长答复核 |
| [0093-READ](inference-sets/records/0093-q8-experts/README.md) | Lab 35B | 草稿首位置注意力前预测前二名中一个冷专家 | 实验保留 | 458/524 命中，等待 8.53→8.80 ms/token，单路 16.082 | 默认关，先降预测开销 |
| [0093-MIX](inference-sets/records/0093-q8-experts/README.md) | Lab 35B | 三项合用及回退检查 | 不采用 | 单路合用 16.103，低于单开四行和单开深度，自动和固定深度各 4 题逐位检查通过 | 保留手动开关 |
| [0092-TIMER](inference-sets/records/0092-q8-auto/README.md) | Lab 35B | 驻留输入按事件循环收集，倒序复核同档性能 | 已采用 | 现场 1/8/1 同进程，单条收集 10–13 ms 降至 0.119 / 0.065 ms | 可手动设置定时窗口 |
| [0092-SWITCH](inference-sets/records/0092-q8-auto/README.md) | Lab 35B | 单进程按批选择线程池、冷专家和手动覆盖 | 已采用 | 单项强制开关及线程数优先，无指定按实际批宽，满 8 路 12 线程首字后融合 | 限 Lab 全 Q8 联合热点模式 |
| [0092-PERF](inference-sets/records/0092-q8-auto/README.md) | Lab 35B | 自动与手动同配置单路及八路正反对照 | 诊断 | 两组交叉共 256 请求输出一致，自动单路 15.32、八路 25.82，手动 15.11/27.46 | 八路尚未证明稳定等速 |
| [0091-WIDE](inference-sets/records/0091-q8-verify/README.md) | Lab 35B | K39 异步主干 8 路 12 线程复核 0068 读完即算 | 实验保留 | 两轮八路 20.976→22.835，+8.86%，输出一致 | 仅按需 COLD_FUSE=decode，未达 25 |
| [0091-VERIFY8](inference-sets/records/0091-q8-verify/README.md) | Lab 35B | 单路七候选真实验证与回滚 | 诊断 | 强制提议 15.771→10.549，166 个完整块主模型平均 273.72 ms，提交 2.867 | 仅测 MTP 成本，未接入 DFlash2 |
| [0091-COLD](inference-sets/records/0091-q8-verify/README.md) | Lab 35B | 四路异步主干读完即算 ABBA | 不采用 | 四路 21.159→21.741，反向回退，含首字 8.700→8.604，输出一致 | 维持原调度 |
| [0090-ROOM](inference-sets/records/0090-q8-pipeline/README.md) | Lab 35B | 原版固定 K42 对比异步主干 K39，32 题、长答和多路 | 实验保留 | K42→K39 异步主干，ABBA 单路 13.905→15.769，长答 13.538→15.973，四路 17.929→18.795 | 固定 28/32 不变，默认关，四路未达 25 |
| [0090-HOT](inference-sets/records/0090-q8-pipeline/README.md) | Lab 35B | Q8 热点单次提交与中间量驻 GPU | 不采用 | 等槽两轮 13.376→13.184，−1.44%，ID 1 改变 | 近似链保留供误差诊断，默认关 |
| [0090-DENSE](inference-sets/records/0090-q8-pipeline/README.md) | Lab 35B | 40 层大输入投影常驻 GPU | 实验保留 | 等槽 13.376→14.504，+8.44%，32 题输出一致 | 仅 40 个输入投影，显存增加 720 MiB |
| [0090-ASYNC](inference-sets/records/0090-q8-pipeline/README.md) | Lab 35B | 投影提交与 CPU 侧矩阵并行 | 实验保留 | 同步 14.504→异步 15.688，+8.16%，输出一致 | 需 DENSE，启用见 Lab README |
| [0090-GLOBAL](inference-sets/records/0090-q8-pipeline/README.md) | Lab 35B | 全局显存槽排序与 CPU 在线分配 | 不采用 | 等槽 13.376→13.009，−2.74%，输出一致 | 未分开 GPU 初始分配和 CPU 在线限额 |
| [0090-ALL](inference-sets/records/0090-q8-pipeline/README.md) | Lab 35B | 四开关联用 | 不采用 | 组合 15.483，低于异步 15.688，ID 1、30 改变 | 保留对照，默认关 |
| [0090-DRAFT](inference-sets/records/0090-q8-pipeline/README.md) | Lab 35B | DFlash2 兼容性与验证成本研究 | 诊断 | 已核对专用 5 层草稿，BF16 权重与单路 KV 约 764 MiB | 仅容量与收支门槛，未跑 DFlash2 |
| [0089-CHAIN](inference-sets/records/0089-gsq-chain/README.md) | Lab 35B | GSQ 三投影同一命令列表、GPU 激活和按序归约 | 实验保留 | 同权重单路 ABBA 13.332→14.234，三层耗时 −48.93% | 新题 7 输出改变，默认关闭 |
| [0087-IQ3-13](records/lab-iq3-02/README.md) | Lab 35B | 只替换第 13 层定位新增失败 | 实验保留 | 28/32，第 5 题仅在已测三层组合退步 | 复用 0087 严格判分 |
| [0088-GSQ](inference-sets/records/0088-iq3/README.md) | Lab 35B | 三层 IQ3 与其余 Q8 热点并用 | 实验保留 | 新题 ABBA K36 单路 14.246→14.307，反序和长答退步 | 不改默认 |
| [LAB-IQ3-DX](records/lab-iq3-02/README.md) | Lab 35B | 分层 IQ3_XXS 与 IQ3_S 的 DX12 投影 | 实验保留 | 三层 69599232 值与 CPU 逐位一致，127 ID 一致 | 只验证所选层 |
| [LAB-IQ3-02](records/lab-iq3-02/README.md) | Lab 35B | IQ3_S 解码及与 IQ3_XXS 逐投影混用 | 实验保留 | 新增两层 1536 个矩阵通过 BF16 检查，7＋37 为 28/32，三层 27/32 | 固定题新增 5 号失败 |
| [0087-IQ3](inference-sets/records/0087-iq3/README.md) | 35B Lab | 第 37 层路由专家 IQ3_XXS | 实验保留 | 两组 32 题各 125 token 及停止一致，严格匹配均为 28/32 | 单层功能核验，不排名 |
| [LAB-IQ3-01](records/lab-iq3-01/README.md) | 35B Lab | GSQ-RCO IQ3_XXS 文件核对、专家解码 | 实验保留 | d55cf4a，768 矩阵对 BF16 平均余弦 0.979609，816→294 MiB | 仅第 37 层，不改默认 |
| [0055-06](inference-sets/records/0055-gguf-fresh/README.md) | Qwen3 CPU | 新题 06 | 诊断 | 0.6B 首次单路 176.04 t/s，512/512 一致 | 同进程 |
| [0055-4](inference-sets/records/0055-gguf-fresh/README.md) | Qwen3 CPU | 新题 4 | 诊断 | 4B + 0.6B 草稿首次单路 19.44 t/s，512/512 一致 | 同进程 |
| [CACHE-TRIM-0037](records/cache-trim-0037/README.md) | 35B 混合 | 0037 按现有策略精简未加载的文件 | 已采用 | 对照 0065 单路和 8 路各 32 题，1024 个输出 token 全部匹配，移除 7.64 GiB | 当前 policy 专用，变更需重建完整缓存 |
| [CACHE-CLEANUP-RUST-R1-4B](records/cache-cleanup-rust-r1-4b/README.md) | 工作区清理 | Rust 调试缓存、R1 重复盘、4B GGUF 副本 | 已采用 | 释放空间实测 11.43 GiB。R1 独立文件已试还原，4B 启动脚本路径及文件摘要已核对 | 未启动推理或来宾，按需恢复旧 R1 盘 |
| [CACHE-CLEANUP-0034-0036](records/cache-cleanup-0034-0036/README.md) | 35B 缓存 | 用户确认清理旧列布局与双精度中间权重 | 已采用 | 释放 41.529 GiB，保留校验清单及 0037 运行权重 | 复跑 0034 列布局、0036 或重新打包 0037 前需重建相应缓存 |
| [0086-LANES](inference-sets/records/0086-q8-share/README.md) | 35B DX12 | 全 Q8 联合验证 LANES | 实验保留 | 固定题 1、4、8 路分别 8/8 与双路一致 | 只验功能，无单路速度结论 |
| [0086-DIRECT](inference-sets/records/0086-q8-share/README.md) | 35B DX12 | 全 Q8 联合验证 DIRECT | 实验保留 | 直接向量读取，固定题 8/8 一致，KV 段 0.631→0.432 ms/token | 仅原生 AVX512F 与 FP16 |
| [0086-PAGE](inference-sets/records/0086-q8-share/README.md) | 35B DX12 | 全 Q8 联合验证 PAGE | 实验保留 | 公共头封存 22 页，固定题 8/8 一致 | 写入回滚隔离，未证实峰值内存下降 |
| [0086-DEPTH](inference-sets/records/0086-q8-share/README.md) | 35B DX12 | 全 Q8 联合验证 DEPTH | 实验保留 | 最多 8 候选，固定题 5–8 位 34 次均采纳 | 组合新题每轮 5 次全拒绝 |
| [0086-REUSE](inference-sets/records/0086-q8-share/README.md) | 35B DX12 | 全 Q8 联合验证 REUSE | 实验保留 | 相同输入少算 11818 个 CPU 和 9302 个 GPU 向量 | 组合新题无命中 |
| [0086-ALL](inference-sets/records/0086-q8-share/README.md) | 35B DX12 | 全 Q8 联合验证 ALL | 实验保留 | 新题双路 32 题 ABBA 17.67→17.66，输出一致 | 正向 +4.62%，反向 −4.77%，不改默认 |
| [0085-KV](inference-sets/records/0085-q8-kv/README.md) | 35B DX12 | 全 Q8 联合验证 KV FP32 与 FP16 | 实验保留 | 历史 4 题一致，32 新题 ABBA 14.51→14.70，4 题文本变化 | AIOS_LAB_KV=fp16 可选，默认 FP32 |
| [0084-256](inference-sets/records/0084-q8-256/README.md) | 35B DX12 | 0084 同题 256 上限，调换起始顺序 BAAB | 不采用 | 32 题 BAAB 输出一致，短答 13.94→14.35，长答 15.37→15.06，合计 15.09→14.93 | 双向长答下降，保持默认关 |
| [0084-ORDER](inference-sets/records/0084-q8-overlap/README.md) | 35B DX12 | 首字后先发起冷专家读取再提交热点 | 实验保留 | 四题回放一致，新题 32 题 ABBA 14.34→14.65，+2.18%，12 题变慢，逐 token 一致 | A2 读取偏慢，转同题 256 验证 |
| [0083-NOPOLL](inference-sets/records/0083-gguf-dx/README.md) | 4B 和 0.6B | 不启动外部监控的复测 | 实验保留 | 单路 32 题 4B 17.83→19.44，0.6B 116.64→152.96，逐题无退步 | 各并发档前 8 题。2、4 路方向不稳，8 路分别 −4.78%、−8.69% |
| [0083-4B](inference-sets/records/0083-gguf-dx/README.md) | 4B Q4_K_M | DX12 Q6_K 输出与 CPU 正反比较 | 实验保留 | 32 题各档与 8 题长答均一致。监控下单路 13.65→19.00，64 token 13.36→18.87 | 无监控短答 +9.04%，8 路前 8 题 −4.78%，手动启用 |
| [0083-06](inference-sets/records/0083-gguf-dx/README.md) | 0.6B Q4_K_M | DX12 Q6_K 输出与 CPU 正反比较 | 实验保留 | 32 题各档与 8 题长答均一致。监控下单路 96.38→143.01，64 token 90.57→142.45 | 无监控短答 +31.14%，8 路前 8 题 −8.69%，手动启用 |
| [20261221-GGUF-DX](records/20261221-gguf-dx/README.md) | 4B 和 0.6B | 自研 Q6_K DX12 词表，CPU 计算主干 | 已采用 | 每个模型 0054 单路 32/32、多路 14/14，115319424 个分数逐位一致，边界和文本 6/6 | 选配，默认 CPU。35B Q8 共享 DLL 回归 4/4 |
| [20261221-GENERAL](records/20261221-general-lab/README.md) | 通用引擎 | 新程序接入多模型生成和文本入口 | 已采用 | 4B、0.6B 各 32/32 与 0054 一致，35B 4/4 与 0068 一致。补齐 resident 模块，修正 DX12 日志读取 | 小模型 CPU、35B 混合，其他架构仅合成测试，不做性能排名 |
| [0082-REPEAT](inference-sets/records/0082-q8-ple-repeat/README.md) | 35B DX12 | 0082 首次原题复跑预填充期间监控中断后独立复测 | 未复现 | 0081 组合 E 全 32 题逐步一致，29 号首字 1.303 秒，生成 15.45 token/s，PLE 0.74 ms/token | 首次异常记录保留，两次均不计入新题排名 |
| [0082-WARM](inference-sets/records/0082-q8-ple/README.md) | 35B DX12 | 读取接近时补测 A3→D3，反向用 D2→A2 | 不采用 | 256 组 14.74→14.83，反序 +0.74%、正序 +0.41%。两组各 5/8 长题变慢，去掉 1 号合并 −0.24% | 投影耗时 −1.89%，默认关。逐题分析舍入断言已修正，未改结果 |
| [0082-PLE](inference-sets/records/0082-q8-ple/README.md) | 35B DX12 | 拆解 PLE 查表、文件读取、K/V 投影和后处理 | 已采用 | 仅实验计时，默认关。0081 原题 E 两轮输出一致，29 号生成 PLE 3.46、0.74 ms/token。首次首字阶段监控中断，独立复跑 | 历史 16.98 未复现，额外时间 85% 集中在第 30 至 49 步，根因未定 |
| [0082-QUAD](inference-sets/records/0082-q8-ple/README.md) | 35B DX12 | 全 Q8 单路 256 上限独立复测四行线性输入投影 | 不采用 | 园艺题池耗尽后补题原种子重试。8 长 24 短 ADDA 输出一致，长答 13.97→14.68，正序 +9.29%、反序 +0.74% | 首轮表读取相差 2.47 ms/token，不能归因于投影，另见 0082-WARM |
| [0081-REUSE](inference-sets/records/0081-q8-combined/README.md) | 35B DX12 | 全 Q8 单路独立长答复核跳过提示快照并复用缓冲 | 实验保留 | A→C 首字 −10.29%，混排含输入 +2.88%，长答生成 14.63→14.65 | 256 组正序 −1.60%，默认关 |
| [0081-QUAD](inference-sets/records/0081-q8-combined/README.md) | 35B DX12 | 四行线性输入投影独立长答复测 | 实验保留 | A→D 长答 14.63→14.84，256 组正反 +1.20% 和 +2.03% | 128 组反序 −0.83%，默认关 |
| [0081-BOTH](inference-sets/records/0081-q8-combined/README.md) | 35B DX12 | 回滚缓冲复用与四行线性投影组合 | 不采用 | ACDEEDCA 输出一致，A→E 首字 −11.30%，长答 −2.56%，256 组 −3.91% | 29 号 PLE 首次波动，去掉该题 256 组仍 −1.38%，默认关 |
| [0080-SKIP](inference-sets/records/0080-q8-reuse/README.md) | 35B DX12 | 复核 0079 单独跳过提示词快照 | 实验保留 | 全 Q8 单路 A→B 首字 −11.05%，生成 14.25→14.02 | 复现退步，默认关 |
| [0080-REUSE](inference-sets/records/0080-q8-reuse/README.md) | 35B DX12 | 跳过提示词快照并跨请求复用回滚缓冲 | 实验保留 | B→C 生成 +2.34%，A→C 首字 −10.70%，含输入 +5.47%，生成 +0.69% | 相对 A 反序生成 −1.96%，保留 240 MiB，默认关 |
| [0080-QUAD](inference-sets/records/0080-q8-reuse/README.md) | 35B DX12 | 仅线性注意力输入投影四行共享激活 | 实验保留 | A→D 投影 10.80→10.48 ms/token，生成 14.25→14.52，正反 +3.71% 和 +0.09%，逐题相同 | 通过本批筛选，反序差异小，长答待测，默认关 |
| [0079-UNDO](inference-sets/records/0079-q8-undo/README.md) | 35B DX12 | 分块预填充跳过已知位置的回滚副本 | 实验保留 | 32 新题 ABBA 平均首字 1.139→1.010 秒，含输入 +4.14%，生成 14.30→13.98，逐题一致 | 生成 −2.28%，默认关。首次达到新草稿深度时延迟升高，复用缓冲区后再测 |
| [0078-CORE](inference-sets/records/0078-q8-timing/README.md) | 35B DX12 | 分阶段计时主模型注意力、投影、状态、混合及等待 | 诊断 | 32 题关开开关 13.54→13.78，方向不一致。生成投影 18.48、冷读等待 9.34 ms/token，首字前快照 83.68 ms/题 | 输出一致，AIOS_LAB_CORE_STATS 默认关，不计提速 |
| [0077-TRACE](inference-sets/records/0077-q8-stage/README.md) | 35B DX12 | 采集按序分阶段 CPU 专家路由，校验 LRU 回放 | 诊断 | 初版漏记公共头，首题 668 对 477。补录 40 层初态后 19,720 条路由逐题回放一致 | 仅校准，不计速度 |
| [0077-PLAN](inference-sets/records/0077-q8-stage/README.md) | 35B DX12 | 预填充与生成分别选择保护名额 | 诊断 | 0075 分半校准 25 组，选 64/32，首字前未命中 5484→5182，生成 4591→4588 | 离线重算全部 32 题的排名后冻结 |
| [0077-STAGE](inference-sets/records/0077-q8-stage/README.md) | 35B DX12 | 全 Q8 分阶段保护热点 CPU 专家 | 实验保留 | 32 题 ABBA 13.33→13.69，配对 +2.02% 和 +3.41%，生成未命中 −1.88%，输出一致 | 首测通过，复核顺序 |
| [0077-ORDER](inference-sets/records/0077-q8-stage/README.md) | 35B DX12 | 相同 32 题反转顺序 BAAB 复核波动 | 实验保留 | BAAB 13.65→13.55，八轮 13.49→13.62（+0.97%），冷读等待 10.08→9.95 ms/token，逐题输出一致 | 反序 −0.75%，默认关，先分解非 MoE 开销 |
| [0076-PLAN](inference-sets/records/0076-q8-slots/README.md) | 35B DX12 | 固定 CPU 3840 槽，按历史路由调整各层容量 | 诊断 | 0066 表静态未覆盖量 19133→17744，−7.26%，通过筛选 | 非 LRU 实测 |
| [0076-SLOTS](inference-sets/records/0076-q8-slots/README.md) | 35B DX12 | 固定总量按层分配 CPU 专家缓存 | 实验保留 | 首轮 ABBA 13.79→14.78，生成未命中 +2.10%，输出一致 | 未通过未命中条件，末轮基线偏低，复核顺序 |
| [0076-ORDER](inference-sets/records/0076-q8-slots/README.md) | 35B DX12 | 0076 同题反转运行顺序 BAAB | 不采用 | 反序 14.07→13.79，八轮 13.93→14.27，生成未命中 +2.10%，逐题相同 | AIOS_LAB_LAYER_SLOTS 默认关，分阶段校准后再测 |
| [0075-VERIFY](inference-sets/records/0075-q8-hits/README.md) | 35B DX12 | 全 Q8 命中 gate/up 并行逐位复算 | 诊断 | 历史四题 2,152 个向量、4,407,296 个标量逐位一致，输出及停止原因匹配 | AIOS_LAB_PAIR_HITS=verify 仅用于复算 |
| [0075-HITS](inference-sets/records/0075-q8-hits/README.md) | 35B DX12 | 全 Q8 命中小批次 gate/up 并行 | 不采用 | ABBA 13.83→13.37，命中 11.87→10.97，冷读等待 10.38→11.31 ms/token，输出一致 | 单路默认关，改善读取重叠后再测 |
| [0074-VERIFY](inference-sets/records/0074-q8-moe/README.md) | 35B DX12 | 全 Q8 冷专家逐位校验 | 诊断 | 首次启动脚本误判复算类型，修复后重跑。两次各 294 次全向量一致，历史四题一致 | AIOS_LAB_COLD_ROWS=verify 不计速度 |
| [0074-MOE](inference-sets/records/0074-q8-moe/README.md) | 35B DX12 | 全 Q8 分解共享专家、缓存命中、未命中计算与等待 | 诊断 | 单路 MoE 32.38 ms/token，命中计算 12.01、冷读等待 10.26 | AIOS_LAB_MOE_STATS=1 |
| [0074-ROW](inference-sets/records/0074-q8-moe/README.md) | 35B DX12 | 全 Q8 冷专家单任务按行并行 | 不采用 | ABBA 13.36→11.71，首轮两题异常，反向仍 −1.11%，输出一致 | AIOS_LAB_COLD_ROWS 默认关，单任务占比上升后再试 |
| [0073-VERIFY](inference-sets/records/0073-q8-draft/README.md) | 35B DX12 | 全 Q8 草稿词表逐位复算 | 诊断 | 对照 0068 四题，58 次共 2,375,680 个草稿分数与 CPU 逐位一致，主词表和热点复算通过 | 不计入测速 |
| [0073-DRAFT](inference-sets/records/0073-q8-draft/README.md) | 35B DX12 | 全 Q8 草稿复用 GPU 主词表 | 实验保留 | 32 题 ABBA 14.278→14.335，正向 +1.82%、反向 −1.01%，草稿耗时 −19.10%，输出一致 | AIOS_LAB_Q8_DRAFT 默认关，减少回读或可重叠后再测 |
| [0072-LENGTH](inference-sets/records/0072-q8-length/README.md) | 35B DX12 | 全 Q8 首字后才回调，128 及 256 上限独立长答 | 不采用 | 32 题 ABBA 混排 13.73→13.42，128 和 256 各四题 −2.72% 和 −1.43%，输出一致 | 单路默认关，读算队列变化后再试 |
| [0071-PHASE](inference-sets/records/0071-q8-phase/README.md) | 35B DX12 | 全 Q8 新增首字前后等待统计 | 诊断 | 32 题单路原方式冷专家等待占首字前 23.22%、首字后 11.77% | 保留 AIOS_LAB_PHASE_STATS=1 |
| [0071-DECODE](inference-sets/records/0071-q8-phase/README.md) | 35B DX12 | 首字后才启用冷专家读完即算 | 实验保留 | ABBA 14.79→14.44，16 上限 −6.20%，64 上限四题 +4.65%，输出一致 | 单路默认关，长答需独立复测 |
| [0070-FENCE](inference-sets/records/0070-q8-fence/README.md) | 35B DX12 | 全 Q8 热点专家轮询 400 微秒 | 不采用 | 10 线程单路新题 ABBA 13.80→13.51，CPU 时间 +1.73%，四题复算和新题逐 token 一致 | 仅独立实验开关，默认关，队列粒度变化后再试 |
| [0069-LONG](inference-sets/records/0069-q8-mixed/README.md) | 35B DX12 | 全 Q8 独立长题与连续处理 | 未测 | 0068 冻结版本与 cold68 后的新题已准备，用户打断后转为核对版本沿革，未启动长题 | 保留 mix69 输入和原参数，不能计分 |
| [0069-ORDER](inference-sets/records/0069-q8-mixed/README.md) | 35B DX12 | 8 路长短混排与按输出上限分组 | 未测 | 已生成输入，未启动 8 路排序对照 | 随 0069-LONG 暂停，不能计分 |
| [0069-GPU](inference-sets/records/0069-q8-mixed/README.md) | 35B DX12 | 全 Q8 同程序单路 CPU 与 D3D12 热点对照 | 诊断 | 0068 同题同程序，10 线程 96 槽，CPU 6.90、混合 14.40，两轮输出均一致，未复现上轮 15.38 | CPU 异常偏低，历史 0042 为不同题和配置，尚未做版本对照 |
| [0068-FUSE](inference-sets/records/0068-q8-cold/README.md) | 35B DX12 | 全 Q8 热点混合，冷专家权重就绪即计算 | 实验保留 | 单路短题 15.38→14.97，256 长题 14.51→14.85，输出一致。保持默认关 | 固定 42、96 槽、10 线程，0067-ROOM |
| [0068-GUARD](inference-sets/records/0068-q8-cold/README.md) | 35B DX12 | 共享读取队列的混合精度与全 Q4 防误启回归 | 诊断 | 0065 题面同精度对照通过，开启开关但无全 Q8 热点时未走新路径 | 混合和全 Q4 各四题，非速度排名 |
| [0068-WAVE](inference-sets/records/0068-q8-cold/README.md) | 35B DX12 | 全 Q8 读完即算，2/4/8 路同版对照 | 实验保留 | 两轮 2 路 18.90→19.34，4 路 23.67→23.10，8 路 22.61→23.98，跨宽度逐 token 一致 | 8 线程，8 路 8 波全更快，不默认开启 |
| [0068-THREAD](inference-sets/records/0068-q8-cold/README.md) | 35B DX12 | 全 Q8 8 路固定开启冷专家就绪即算，扫描 8/10/12/16 线程 | 实验保留 | 同题两轮合并 23.98/22.81/25.04/24.04，逐 token 一致 | 12 线程一轮低于 25，另测 0068-T12 |
| [0068-T12](inference-sets/records/0068-q8-cold/README.md) | 35B DX12 | 全 Q8，8 路 12 线程读完即算开关复核 | 实验保留 | 关闭 23.95，开启 25.51，提升 6.5%。含扫描四轮合并 25.27，输出一致 | 同题三轮过 25，一轮低于 25。8 路建议开启，单路短题仍关闭，待长短混合验证 |
| [0067-ROOM](inference-sets/records/0067-q8-room/README.md) | 35B DX12 | 全 Q8 启动按 DXGI 预算选择热点专家 | 实验保留 | 固定 42→自动 45，两轮短题 14.63→13.80、长题 13.69→13.88、四路 21.92→21.07。固定 42 单轮 15.22。逐位复算通过，修正检查器对 EOS 的假设 | 0066-ALIGN，本机优先 42，auto 只按启动预算选容量 |
| [0066-HOT](inference-sets/records/0066-q8-hot/README.md) | 35B DX12 | 全 Q8 每层 24/36 个热点专家和 GPU 词表 | 实验保留 | 88 槽 32 题正反合并 CPU 10.97、36 个热点 13.47，词表单次 10.25。24 个逐位通过 | 原 CPU 冻结，校准 0063，0066 新题生成耗尽补题 |
| [0066-RAM](inference-sets/records/0066-q8-hot/README.md) | 35B DX12 | 全 Q8 CPU 专家缓存容量 | 诊断 | 112 槽超可用余量，保护拒绝。42 个热点 88→96 槽四题 12.01→12.53，长题单次 11.10→14.52 | 96 槽需关注系统余量和分页 |
| [0066-PLUS](inference-sets/records/0066-q8-hot/README.md) | 35B DX12 | 42 个热点与 CPU 冷专家预读 | 实验保留 | 96 槽 CPU→混合两轮短题 11.26→13.70，长题 11.78→14.26。开预读长题降至 12.11，不采用 | 同格式输出一致，复算通过，单次启动未摊平 |
| [0066-THREAD](inference-sets/records/0066-q8-hot/README.md) | 35B DX12 | 全 Q8 256 输出 6/8/10/12/16 线程 | 诊断 | 6/10/12 线程与 8 线程从第 143 个输出分歧，16 线程一致但较慢 | 保留首次失败，跨线程不计入排名 |
| [0066-WAVE](inference-sets/records/0066-q8-hot/README.md) | 35B DX12 | 全 Q8 8 线程 96 槽每层 42 个热点并发 | 实验保留 | 2/4/8 路 CPU 8.39/10.19/10.21，混合 16.67/21.42/20.19，各宽度输出一致 | 单轮 CPU 偏慢，待反向复核，未达 25 |
| [0066-ABI](inference-sets/records/0066-q8-hot/README.md) | 35B DX12 | 第二版 DX12 修改后混合精度、全 Q4 四题复算 | 诊断 | 词表 20113920、Q4 词表和末 10 层专家 52277760 个标量逐位一致，输入和输出对照 0065 CPU 一致 | 不计入速度 |
| [0066-ALIGN](inference-sets/records/0066-q8-hot/README.md) | 35B DX12 | 独立版混合门控分块尾部统一 AVX-512 sigmoid | 实验保留 | 最小测试先失败后通过，第三版 6/8/10/12/16 线程 256 token 与原 8 线程 CPU 全部一致。混合 10 线程两轮合并 14.82，8 线程短题 10.78→13.51 | 仅独立实验版，跨线程同题验证，仍未达 15，混合精度及全 Q4 四题通过 |
| [0065-MIX](inference-sets/records/0065-lab-formats/README.md) | 35B DX12 | Q8＋局部 Q4 的 CPU 与 GPU 词表 | 实验保留 | 32 题 1 路 12.87→12.88，8 路 16.38→16.72，额外启动成本未摊平，输出一致 | 单轮，生成题库耗尽已保留原种子补题，需质量与反向验证 |
| [0065-Q4](inference-sets/records/0065-lab-formats/README.md) | 35B DX12 | 独立引擎全 Q4 单路和 8 路正反复测 | 实验保留 | 单路 CPU 22.88、GPU 词表 25.41，CPU 末轮反超。8 路 CPU 41.59、词表加末 10 层 40.89，输出一致 | 不更改默认 |
| [0064-HEAD](inference-sets/records/0064-dx-q8/README.md) | 35B DX12 | 独立引擎全 Q8 词表投影和组内选词 | 实验保留 | 两道 128 上限 ABBA，11.655→12.032，启动成本增加，75 位置逐位一致，着色器首编失败已修复 | 显式 AIOS_LAB_Q8_DX12=head |
| [0064-WAVE](inference-sets/records/0064-dx-q8/README.md) | 35B DX12 | 全 Q8 2/4/8 路正反两轮对照 | 不采用 | 纯 CPU 13.63/15.60/14.52，GPU 词表 13.32/15.18/14.13，逐题一致 | 保留 CPU 并发默认 |
| [0064-BOTH](inference-sets/records/0064-dx-q8/README.md) | 35B DX12 | 全 Q8 GPU 词表加提前读 1 个专家 | 不采用 | 32 题 CPU 10.74/11.36，词表 10.96，组合 11.12 | 处在对照波动范围 |
| [0063-LAB](inference-sets/records/0063-lab-q8/README.md) | 35B CPU | 从原 CPU 标签只读装配独立引擎 | 已采用 | 原目录与 9337812 无 Git 内容差异，0062 前四题输入输出与停止原因一致 | SHA2 仅用于校验，独立输出 |
| [0063-PREF](inference-sets/records/0063-lab-q8/README.md) | 35B CPU | 全 Q8 联合解码预读 1 或 2 个专家 | 实验保留 | 预读 1 个，ABBA 32 题单路 11.23→11.42，全程 5.524→5.528，预读命中 63.6%，无输出差异 | 默认关，2 个仅四题 10.96 |
| [0063-SLOTS](inference-sets/records/0063-lab-q8/README.md) | 35B CPU | 全 Q8 88 与 96 槽及向量选词单开关 | 不采用 | 四题基线 10.88，96 槽 10.93 多约 1 GiB，向量 11.00 | 仍取 88 槽和标量 |
| [0062-MAP8](inference-sets/records/0062-cpu-transfer/README.md) | 35B CPU | 全 Q8 按需映射与向量选词 | 不采用 | 4 题 9.41→4.41 t/s，峰值 14.21→20.78 GiB，含首轮缺页 | 仅独立实验版 |
| [0062-MAPM](inference-sets/records/0062-cpu-transfer/README.md) | 35B CPU | 混合精度按需映射与向量选词 | 不采用 | 4 题 10.31→6.25 t/s，峰值 13.21→21.05 GiB | 保留补偿，未采用映射 |
| [0062-TOP](inference-sets/records/0062-cpu-transfer/README.md) | 35B CPU | 源自 DX12 的分组选词移植 AVX-512 | 实验保留 | 32 题全 Q8 9.95→10.79，混合 11.74→11.49，全 Q4 两轮方向相反，输出一致 | 0063 独立复核 |
| [0062-MTP](inference-sets/records/0062-cpu-transfer/README.md) | 35B CPU | 放宽首步置信门槛，主模型照常验证 | 不采用 | Q4 向量版 32 题 24.89→23.11，尝试 275→332，接受 216→236 | 仍取 1.5 |
| [0061-BUILD](inference-sets/records/0061-dx-tune/README.md) | 35B GPU CPU | 重建后校验三条路径 | 诊断 | 97 通过 30 忽略，三种 GPU 分工投影回算及输出一致 | 0061-SPLIT |
| [0061-LONG](inference-sets/records/0061-dx-tune/README.md) | 35B GPU CPU | 末 10 层，256 token | 诊断 | 256 解码 20.39 → 23.68，含启动慢 0.64 秒 | 0060，同题双向 |
| [0061-REPRO](inference-sets/records/0061-dx-tune/README.md) | 35B GPU CPU | 0053 同题 8 路复测 | 诊断 | 预热后本版 CPU 46.47 → 混合 49.15，旧 CPU 48.65 | 0053，同题两轮，未超历史全程 |
| [0061-PREFIX](inference-sets/records/0061-dx-tune/README.md) | 35B GPU CPU | 公共系统头复用，同题对照 | 诊断 | 8 路全程无前缀 17.28，复用 20.74，首批计开销 | 0061-WIDTH |
| [0061-HEAD](inference-sets/records/0061-dx-tune/README.md) | 35B GPU CPU | 仅卸载词表，保留 CPU 投影融合 | 实验保留 | 仅词表单路 25.23，8 路 42.50 | 0060-DXHEAD，默认关闭 |
| [0061-SPLIT](inference-sets/records/0061-dx-tune/README.md) | 35B GPU CPU | 固定分配末段路由专家 | 实验保留 | 末 10 层单路 +10.02%，8 路 +6.35%，反向一轮无优势 | 0060-DX，默认关闭 |
| [0061-WIDTH](inference-sets/records/0061-dx-tune/README.md) | 35B GPU CPU | 不同并发和线程 | 诊断 | 16 线程 1/2/4/8 路 25.95/33.00/38.99/44.10，32 线程更慢 | 0053，参见 0061-REPRO |
| [0060-DX](inference-sets/records/0060-gpu-experts/README.md) | 35B GPU | D3D12 流式专家、注意力投影和输出层 | 诊断 | 解码短 11.02 长 9.34，搬运代价大 | 0059，后续 0061 |
| [0060-DXMIX](inference-sets/records/0060-gpu-experts/README.md) | 35B GPU CPU | D3D12 投影与 CPU 专家 | 诊断 | 短 24.87 长 18.77，均低于 CPU | 0059 |
| [0060-DXHEAD](inference-sets/records/0060-gpu-experts/README.md) | 35B GPU CPU | D3D12 输出层缩减回读 | 实验保留 | 单轮解码短 26.65 长 22.73，含启动更慢 | 0059，继续 0061 |
| [0060-FIT](inference-sets/records/0060-gpu-experts/README.md) | 35B GPU | Q4/Q8 纯 GPU 容量 | 诊断 | 主权重 18.35/34.65 GiB 均超出 8151 MiB | 0059 |
| [0060-STREAM](inference-sets/records/0060-gpu-experts/README.md) | 35B Q4 GPU CPU | GPU 按需计算 40 层路由专家 | 中断 | 检查传输成本和输出 | 0059 |
| [0060-SPLIT](inference-sets/records/0060-gpu-experts/README.md) | 35B Q4 GPU CPU | GPU 常驻前 8 层专家，其余 CPU | 中断 | 检查启动成本与吞吐 | 0059 |
| [0060-VERIFY](inference-sets/records/0060-gpu-experts/README.md) | 35B Q4 GPU CPU | 专家向量逐位复核 | 中断 | 对照原生 CPU | 0059 |
| [0059-GPU12](inference-sets/records/0059-q4-head/README.md) | 35B Q4 CPU GPU | 12 线程卸载输出层 | 实验保留 | 解码 24.13 → 22.81，全程 −5.58%，输出一致 | 0059-THREADS，默认关闭 |
| [0059-LONG](inference-sets/records/0059-q4-head/README.md) | 35B Q4 CPU GPU | 12 线程连续解码 | 诊断 | 256 token 解码 19.19 → 21.69，含启动无优势 | 0050 固定题 |
| [0059-REPEAT](inference-sets/records/0059-q4-head/README.md) | 35B Q4 CPU GPU | 8 线程进程内重复 | 中断 | 未启动，需求更正为 GPU 优先 | 0059-LONG |
| [0059-MIX](inference-sets/records/0059-q4-head/README.md) | 35B Q4 CPU GPU | 12 线程四路混合 | 诊断 | 解码 29.81 → 30.26，全程 19.58 → 19.36 | 0059-GPU |
| [0059-THREADS](inference-sets/records/0059-q4-head/README.md) | 35B Q4 CPU | 8/12 线程交替 | 诊断 | 解码 22.82 → 24.05，反向 8 线程更快 | 0057，保留默认 8 |
| [0059-GPU](inference-sets/records/0059-q4-head/README.md) | 35B Q4 CPU GPU | 8 线程 CUDA 词表投影 | 实验保留 | 解码 25.87 → 24.20，全程 −3.43% | 0059-THREADS，默认关闭 |
| [0059-VERIFY](inference-sets/records/0059-q4-head/README.md) | 35B Q4 CPU GPU | 全词表 logits 逐位比对 | 诊断 | NVRTC 补 DLL 搜索路径后通过，33 位置一致 | 0059-GPU，verify 只作诊断 |
| [0058-UPLOAD](inference-sets/records/0058-gpu-upload/README.md) | GPU Tensor 4B | 复用元数据缓冲 | 回退 | 24 轮逐 token 一致，混合 +0.11%，2 路 −0.20% | dc99050，先测 GPU 阶段占比 |
| [0057-RECHECK](inference-sets/records/0057-auto-pressure/README.md) | 35B CPU | 后续反向对照 | 诊断 | 同题一致，自动按需全程 −2.36%，未证实提速 | 对比 auto2/off3 与 off4/auto5 |
| [0057-AB](inference-sets/records/0057-auto-pressure/README.md) | Windows CPU | AB | 诊断 | 三模型输出一致，4B、0.6B 单路全程 −0.27%、−0.57%，35B 自动按需 | AUTO-RESIDENT |
| [0057-PRESSURE](inference-sets/records/0057-auto-pressure/README.md) | Windows CPU | PRESSURE | 诊断 | 0.6B 真实占用波动两次，32 MiB 断点续读，1024 个 token 一致 | AUTO-RESIDENT |
| [AUTO-RESIDENT](records/auto-resident/README.md) | Windows CPU | GGUF 与 Q4 自动预读 | 已采用 | 4B 与 0.6B 预读，35B 按需，三档短答文本一致 | 仅宿主常驻，未评速度 |
| [0056-original](inference-sets/records/0056-v3-replay/README.md) | 4B Q4_K_M CPU | V3 original | 诊断 | 原题草稿 23.51、8 路 85.14，内置校验通过 | 8 线程 64 token |
| [0056-fresh](inference-sets/records/0056-v3-replay/README.md) | 4B Q4_K_M CPU | V3 fresh | 诊断 | 新题草稿 23.44、8 路 84.27，内置校验通过 | 8 线程 64 token |
| [0054-06-preload](inference-sets/records/0054-gguf-resident/README.md) | Qwen3 CPU | 06-preload | 诊断 | 重复题 1/2/4/8 路 256.90/99.32/161.16/273.61 t/s，逐 token 一致 | 宿主 |
| [0054-06-control](inference-sets/records/0054-gguf-resident/README.md) | Qwen3 CPU | 06-control | 诊断 | 重复题 1/2/4/8 路 251.63/96.20/168.54/248.13 t/s，逐 token 一致 | 宿主 |
| [0054-4-preload](inference-sets/records/0054-gguf-resident/README.md) | Qwen3 CPU | 4-preload | 诊断 | 重复题 1/2/4/8 路 20.66/14.24/25.98/43.56 t/s，逐 token 一致 | 宿主 |
| [0054-4-control](inference-sets/records/0054-gguf-resident/README.md) | Qwen3 CPU | 4-control | 诊断 | 重复题 1/2/4/8 路 20.65/14.35/25.09/42.40 t/s，逐 token 一致 | 宿主 |
| [0053-w2](inference-sets/records/0053-resident/README.md) | 35B Q4 | 常驻 2 路 | 诊断 | 16 token 短输出 29.80 t/s，输入输出对齐 | 宿主 CPU |
| [0053-w4](inference-sets/records/0053-resident/README.md) | 35B Q4 | 常驻 4 路 | 诊断 | 16 token 短输出 40.25 t/s，输入输出对齐 | 宿主 CPU |
| [0053-w8](inference-sets/records/0053-resident/README.md) | 35B Q4 | 常驻 8 路 | 诊断 | 16 token 短输出 48.65 t/s，输入输出对齐 | 宿主 CPU |
| [0053-w1](inference-sets/records/0053-resident/README.md) | 35B Q4 | 常驻 1 路 | 诊断 | 16 token 短输出 24.53 t/s，输入输出对齐 | 宿主 CPU |
| [0052-full](inference-sets/records/0052-resident/README.md) | 35B Q4 | full | 诊断 | 容量不足，核心与查表合计 56.95 GiB，未运行 | Windows |
| [0052-q4](inference-sets/records/0052-resident/README.md) | 35B Q4 | q4 | 诊断 | 预读 11.58 秒，单进程 96 题末采样驻留 98.89%，两轮 27.31 t/s | Windows |
| [0052-control](inference-sets/records/0052-resident/README.md) | 35B Q4 | control | 诊断 | 不预读同进程两轮 26.03 t/s，输出一致 | Windows |
| [0050-frozen](inference-sets/records/0050-accept/README.md) | CPU Q4 | frozen | 诊断 | 原程序 1/2/4/8 路 25.38/27.72/33.79/36.32 t/s | 独立宿主 |
| [0050-0045](inference-sets/records/0050-accept/README.md) | CPU Q4 | 0045 | 诊断 | 逐位置单路 26.12，4 路 −9.6%，只保留可选 | 独立宿主 |
| [0050-default](inference-sets/records/0050-accept/README.md) | CPU Q4 | default | 诊断 | 分块单路 26.79，2/4 路 −5.3%/−2.0%，输出一致 | 独立宿主 |
| [0051-isolation](inference-sets/records/0051-isolation/README.md) | CPU Q4 | isolation | 诊断 | 4B 和 0.6B 各 256/256 跨开关一致 | 独立宿主 |
| [0049-frozen](inference-sets/records/0049-prefill/README.md) | 35B Q4 | frozen | 诊断 | 单路短输出与冻结基线 32/32 一致，未验收吞吐 | 仅联合解码 |
| [0049-0045](inference-sets/records/0049-prefill/README.md) | 35B Q4 | 0045 | 诊断 | 单路短输出与冻结基线 32/32 一致，未验收吞吐 | 仅联合解码 |
| [0049-chunked](inference-sets/records/0049-prefill/README.md) | 35B Q4 | chunked | 诊断 | 单路短输出与冻结基线 32/32 一致，未验收吞吐 | 仅联合解码 |
| [0048-mmap](inference-sets/records/0048-cache/README.md) | 35B Q4 CPU | mmap | 诊断 | 分块总耗时 37.42 / 31.67 秒，LRU 后 46.61 秒，32/32 一致 | 不改默认 |
| [0048-lru](inference-sets/records/0048-cache/README.md) | 35B Q4 CPU | lru | 诊断 | 192 槽 9446 缺失，37.81 秒，15/32 输出变化 | 不改默认 |
| [0048-no-chunk](inference-sets/records/0048-cache/README.md) | 35B Q4 CPU | no-chunk | 诊断 | 关闭分块正反序 45.31 / 45.00 秒，解码未稳定改善 | 不改默认 |
| [0046-35-version](inference-sets/records/0046-cache/README.md) | CPU Q4 | 35-version | 诊断 | 反序新版 24.67 对旧版 26.27 t/s，首字 1.655→0.863 秒，旧首轮异常 | 不改默认 |
| [0046-35-prefix](inference-sets/records/0046-cache/README.md) | CPU Q4 | 35-prefix | 诊断 | 公共模板首字缩短 32–39%，解码无稳定增益，32/32 一致 | 不改默认 |
| [0047-4-prefix](inference-sets/records/0047-cache/README.md) | CPU Q4 | 4-prefix | 诊断 | 4B + 0.6B 草稿，固定模板 19.87→20.53 t/s，逐 token 一致 | 不改默认 |
| [QWEN3-SMALL-20261219](records/qwen3-small-20261219/README.md) | 0.6B / 4B / 35B CPU | 通用 AVX-512 rms_norm + 缓存 RoPE + 公共前缀 KV 缓存 + FP16 AVX-512 注意力快路径 + 通用隐状态近邻库 HiddenBank + 0.6B→4B 无损草稿 + 35B 分块预填充 | 已采用 | 全部逐 token 100% 一致：0.6B 单路 **131.81 t/s**（较 0025-06 +39.8%，冲破带宽墙）、8 路 **484.11–497.09 t/s**（+57%～+61%）；4B 通用路径 8 核：无推测 17.57、HiddenBank 19.42、0.6B 草稿 23.57（+34.1%）、8 路 87.47–91.54 t/s，均未超过 4B 专有路径 0025-A 的 26.51 / 108.61；35B 分块预填充单路首字 1.534→0.947 s（1.62×，首次破 1 秒） | 全部已合入主库公共路径，适用于全尺寸模型 |
| [0045-Q4-STRIPE16](inference-sets/records/0045-q4-stripe16-mmap/README.md) | 35B Q4_0 CPU | 16 行重排 Stripe16Q4 VNNI + 零拷贝 Windows mmap 专家 + AVX-512 mix/norm/conv/gate_delta + 8/12/16 核动态分核 | 已采用 | 全新未见 32 题 0045：1/2/4/8 路 25.54 / 31.82 / 36.07 / 44.11 t/s（较前版 +49%～+63%，P95 118.2 / 109.3 / 175.1 / 293.0 ms，0 缺失 / 0.0 ms 等待，峰值 17.60–18.23 GiB）；256 长回答 20.96 t/s（+40.5%，峰值 11.98 GiB）；0037 QA 24/32 逐 token 一致、无事实退步（22/24 严格、23/24 内容） | AIOS_CPU_WEIGHTS=q4 + q4s16 缓存默认生效，零额外磁盘 |
| [Q4-SYS-20261218](records/q4-systems-20261218/README.md) | 35B Q4_0 CPU | 4 行 VNNI Q4 + 无锁零分配分派 + 融合多矩阵投影 + AVX-512 delta/RoPE（1/2/4/8 路与 QA） | 已采用 | 256 长回答 13.86→14.92 t/s（+7.7% 创新高），2 路 19.51（+2.9%），4 路 24.18（+6.9%，P95 252 ms），单路 P95 降至 166 ms；8 路 v2 修复后 25.20/26.21 t/s；QA 22/24 严格、23/24 内容 | 已合入主引擎默认路径，Q8/Q4 共用无锁分派与融合投影 |
| [0044-Q4-TURBO](inference-sets/records/0044-cpu-q4-turbo/README.md) | 35B Q4_0 CPU | Q4 dpbusd/dpwssd + Q4 16 行草稿头 + 256 槽全常驻 + 8/12/16 核动态分核 | 已采用 | 单路 8 核 dpwssd 16.98 t/s（首字 1.09 s，P95 175 ms），4 路 12 核 22.63 t/s（P95 266 ms），8 路 12 核 dpwssd 25.91 / dpbusd 27.03 t/s（P95 443–461 ms）；QA 22/24 严格、23/24 内容；16 核回落 | AIOS_CPU_WEIGHTS=q4 自动启用 Q4 PackedHead + 动态分核（1/2 路 8 核、4/8 路 12 核） |
| [0043-Q4](inference-sets/records/0043-cpu-full-q4/README.md) | 35B Q4_0 CPU | 全 Q4_0 强制模式（AIOS_CPU_WEIGHTS=q4）+ VNNI Q4 内核 + 192/256 槽常驻（1/2/4/8 路与 QA） | 已采用 | 单路 256 槽 17.36 t/s（首字 1.17 s，+60%）、256 长题 13.86 t/s、2/4/8 路 19.44/22.37/23.83 t/s（P95 184/289/530 ms），峰值 14.7–15.6 GiB；32 题 QA 封闭内容 23/24（严格 22/24），ID 10 有多版本退步 | 显式配置 AIOS_CPU_WEIGHTS=q4 强制全 Q4，默认保持 Q8_0 分层策略 |
| [0042-ACCEPT](inference-sets/records/0042-q8-closure/README.md) | 35B Q8_0 CPU | 最终默认分层策略严格验收（全新未见 32 题 1/2/4/8 路 + 覆盖开关 + 256 长回答 + 32 题 QA） | 已采用 | 零开关未见题 1/2/4/8 路 10.78/11.26/13.75/17.13 t/s（8 路自动部分 Q4 较 off 全 Q8 13.97 快 +22.6%）；256 长回答 9.94 t/s 创新高；4 路全 Q8 与 8 路自动混合 QA 均 32/32 与基线 0 差异 | Q8_0 纯 CPU 严格验收通过并正式结项 |
| [0041-DEFAULT](inference-sets/records/0041-cpu-q8-vnni/README.md) | 35B Q8_0 CPU | 统一默认分层策略（1/2/4 路全 Q8 VNNI Q16 + auto MTP；8 路自动部分 Q4+补偿缓存） | 已采用 | 零手动调优开关，1/2/4 路全 Q8 10.89 / 12.21 / 13.93 t/s（首字 2.65/4.23/5.93 s）；8 路全 Q8 15.31 t/s，自动部分 Q4 17.14 t/s（P95 799 ms，峰值 14.34 GiB） | Q8_0 纯 CPU 结项默认入口，显式设置 AIOS_CPU_RESIDUAL_DIR 时全档按配置执行 |
| [0041-MICRO](inference-sets/records/0041-cpu-q8-vnni/README.md) | 35B Q8_0 CPU | Q8 真实矩阵 VNNI 微基准（dpwssd Q15 / dpbusd Q8 对 FP32，N=1/2/4/8/16） | 诊断 | 单核专家 +100%～+139%，qkv +35%～+121%，lm_head N=16 +62.4%/+117.7%，q16 相对 L2 约 1e-5 | 证实算子级提速显著，整机受限于 8 核 DDR5 带宽 |
| [0041-VNNI](inference-sets/records/0041-cpu-q8-vnni/README.md) | 35B Q8_0 CPU | 全 Q8_0 VNNI Q16 内核（零堆分配）+ 按并发度自适应 MTP（1/2/4/8 路正反两轮） | 实验保留 | 两轮合并 1/2/4/8 路 9.97→10.68（+7.19%）、11.73→12.12（+3.29%）、13.37→14.15（+5.87%）、14.73→15.39 t/s（+4.43%），4/8 路 P95 下降；32 题 QA 与全 Q8 零差异 | AIOS_CPU_Q8_VNNI=q16 与 AIOS_CPU_WAVE_DEPTH=auto，无额外磁盘；首版堆分配负收益已保留；q8 仅诊断保留 |
| [0040-BASE](inference-sets/records/0040-cpu-chain/README.md) | 35B CPU | 0039 单步基线 | 诊断 | 同程序旧算法首测 8.55、13.05、14.00、14.71 t/s | 无前缀、单步 MTP、补偿随基础权重淘汰 |
| [0040-CACHE](inference-sets/records/0040-cpu-chain/README.md) | 35B CPU | 补偿独立缓存与延迟取用 | 实验保留 | 单开首轮 1/8 路 10.10/15.46 t/s，八路补偿提交 9668 → 3780 | 额外占用内存，AIOS_CPU_CORRECTION_CACHE=1 |
| [0040-DEPTH](inference-sets/records/0040-cpu-chain/README.md) | 35B CPU | 逐路动态预测链 | 实验保留 | 单开首轮 1/8 路 11.00/13.87 t/s，八路低于基线 | AIOS_CPU_WAVE_DEPTH=4，限 16 位置，逐路动态调整 |
| [0040-BOTH](inference-sets/records/0040-cpu-chain/README.md) | 35B CPU | 两项联合 1、2、4、8 路 | 实验保留 | 首测 10.51、12.01、15.66、13.97 t/s，2/8 路下降 | 同题 32 条输出一致，另见倒序 |
| [0040-REPEAT](inference-sets/records/0040-cpu-chain/README.md) | 35B CPU | 端点反序复测 | 诊断 | 两轮合并单路 9.32 → 10.66，八路 14.24 → 14.37 t/s | 单路 +14.3%，八路 +0.9% 且方向不一致，未达标 |
| [0040-MID](inference-sets/records/0040-cpu-chain/README.md) | 35B CPU | 2、4 路倒序复核 | 诊断 | 两轮合并二路 12.51 → 12.36、四路 14.28 → 14.43 t/s | 增幅 −1.2% 和 +1.1%，轮间隔 P95 上升，未默认启用 |
| [0040-QA](inference-sets/records/0040-cpu-chain/README.md) | 35B CPU | 0037 固定题质量回归 | 诊断 | 32 题相对 0039 单步全部逐 token 一致，封闭题严格 21/24，内容 23/24 | ID 23 中位数仍错，ID 10 仍有格式指令退步 |
| [0040-FULL](inference-sets/records/0040-cpu-chain/README.md) | 35B CPU | 8 路等长满载回归 | 诊断 | 八路等长 13.96 → 14.94 t/s，全部活跃 14.08 → 15.01 | 8×64 token 序列和停止一致，未达 20 |
| [0039-BASE](inference-sets/records/0039-cpu-joint/README.md) | 35B CPU | 旧 waves 混合单路与 2/4/8 路 | 诊断 | 混合基线两轮合并 8.56、9.98、10.17、14.51 t/s | 8 线程 88 槽，独立 KV，前缀 0，FFN 和词表共享 |
| [0039-SCHED](inference-sets/records/0039-cpu-joint/README.md) | 35B CPU | 整层按专家合并请求和候选并分派 | 实验保留 | 首轮 539440 个任务，合并 223440 个专家位置 | 含输入及 MTP，随联合开关启用，未单独消融 |
| [0039-TILE](inference-sets/records/0039-cpu-joint/README.md) | 35B CPU | 共享矩阵分块，合并解包 | 实验保留 | 首轮分块计算 15118976 份，额外服务 6241664 份 | 逻辑复用，非实测带宽，随联合开关启用 |
| [0039-ASYNC](inference-sets/records/0039-cpu-joint/README.md) | 35B CPU | 按需补偿异步读取 | 实验保留 | 首轮 34745 次补偿提交，开算前就绪 20093 次 | 按需优先，未测独立收益 |
| [0039-MTP](inference-sets/records/0039-cpu-joint/README.md) | 35B CPU | 每路 MTP 和并发联合主模型验证 | 实验保留 | 首轮算分 718，提交 507，采纳 415 | 单步逐路回滚，额外位置不计入请求数 |
| [0039-JOINT](inference-sets/records/0039-cpu-joint/README.md) | 35B CPU | 四项联合纯 CPU 吞吐和质量 | 实验保留 | 首轮 10.26、11.81、14.03、16.38 t/s，32 题逐 token 一致 | AIOS_CPU_JOINT=1 显式启用，未达目标 |
| [0039-QA](inference-sets/records/0039-cpu-joint/README.md) | 35B CPU | 0037 固定题 8 路全 Q8、混合与联合 | 诊断 | 固定题与混合基线 32/32 逐 token 一致，三组封闭题内容均 23/24 | 混合仍有 ID 10 未按要求一句作答，ID 23 三组错误 |
| [0039-REV](inference-sets/records/0039-cpu-joint/README.md) | 35B CPU | 同题各宽度倒序复测 | 诊断 | 两轮合并 10.22、12.03、13.98、16.78 t/s，+19.4%、+20.6%、+37.5%、+15.7% | 同档同题，单路未达 12，并发未翻倍 |
| [0039-FULL](inference-sets/records/0039-cpu-joint/README.md) | 35B CPU | 0037 八路长请求持续满载 | 诊断 | 8×64 等长总解码 12.79 → 14.49 t/s，八路同时活跃 12.79 → 14.56 | 8 题全同，联合峰值 14.12 GiB |
| [0038-REVERSE](inference-sets/records/0038-cpu-weight-share/README.md) | 35B CPU | 八路三档原题反序复测 | 诊断 | 八路两轮分路 11.394、仅 FFN 10.952、两项 12.676 t/s，合用 +11.25%，同题逐 token 一致 | 词表阶段 11.66 → 3.18 ms，FFN 单独仍未获益 |
| [0038-OFF](inference-sets/records/0038-cpu-weight-share/README.md) | 35B CPU | 关闭前缀，FFN 和词表分路计算 | 诊断 | 前缀为零，分路计算 FFN 和输出词表，2/4/8 路 9.465/10.622/11.214 t/s | 同批处理引擎对照，仍共享模型与注意力权重 |
| [0038-FFN](inference-sets/records/0038-cpu-weight-share/README.md) | 35B CPU | 常驻共享专家与路由专家三矩阵跨请求复用 | 实验保留 | 2/4/8 路首测 +1.06%、+2.61%、−6.36%，8 路首批等待偏高 | 同题输出一致，8 路反序单列 |
| [0038-ALL](inference-sets/records/0038-cpu-weight-share/README.md) | 35B CPU | FFN 加词表投影共享 | 实验保留 | 2/4/8 路首测 +1.09%、+11.59%、+9.91%，32 题全同 | waves 缺省 all，单轮结果非稳态保证 |
| [0037-PACK](inference-sets/records/0037-cpu-waves/README.md) | 35B CPU | Q4 基础和差值转换，消除切换组双份读取 | 实验保留 | [转换日志](inference-sets/records/0037-cpu-waves/pack.txt) 共 40 层 85.86 秒，独立文件 30498049652 字节 | 从可信 0036 缓存转换，原文件保留 |
| [0037-SENSE](inference-sets/records/0037-cpu-waves/README.md) | 35B CPU | 逐层相对误差排序与回退 | 诊断 | 1280 个真实专家样本，误差最高第 38 层 7.22%，高误差十层回退 | 样本是校准代理量，整模型另测 |
| [0037-SHARE](inference-sets/records/0037-cpu-waves/README.md) | 35B CPU | 共享导引投影、分组矩阵和跨路复用 | 实验保留 | 八路混合解码复用 16447 个专家位置，20.40%，每份投影对应 8 次判断 | 保留主引擎可选入口，未单独消融 |
| [0037-BASE](inference-sets/records/0037-cpu-waves/README.md) | 35B CPU | 全 Q8 单路及 2/4/8 路 | 诊断 | 单路 8.57，两路 10.74，四路 11.40，八路 12.32 t/s | 同进程行布局，关闭 MTP，按总解码速度计 |
| [0037-MIX](inference-sets/records/0037-cpu-waves/README.md) | 35B CPU | 按层回退与按需补偿单路及 2/4/8 路 | 实验保留 | 首测 6.93、10.55、12.33、13.39 t/s，八路 13.75 GiB | 不同输出长度影响吞吐，满载另测 |
| [0037-FULL](inference-sets/records/0037-cpu-waves/README.md) | 35B CPU | 8 路长输出持续并发 | 诊断 | 8 路各输出 64 token，63 轮全员活跃，12.24 → 13.76 t/s，峰值 13.90 → 13.50 GiB | 仅此固定负载一轮，不作稳定提速或质量断言 |
| [0037-REPEAT](inference-sets/records/0037-cpu-waves/README.md) | 35B CPU | 单路原题逆序复测两组 | 诊断 | 单路复测 8.93 与 8.43 t/s，两轮合并 8.74 与 7.61。首轮 ID 8 长尾未复现 | 结果逐题一致，未证实混合提速 |
| [0037-OLD](inference-sets/records/0037-cpu-waves/README.md) | 35B CPU | 上轮失败原题 8 路复测 | 诊断 | 8 路旧题复测，混合组星期推算恢复，计数仍错，交集和日程有错误 | 未通过质量等价，保持 Q8 默认 |
| [0037-QA](inference-sets/records/0037-cpu-waves/README.md) | 35B CPU | 并发隔离与回答质量 | 诊断 | 两组 2、4、8 路分别与同精度单路逐 token 一致。封闭新题严格 19 与 21，内容均 23/24，ID 10 一句要求退步 | 不能证明质量等价 |
| [0036-PACK](inference-sets/records/0036-cpu-guided/README.md) | 35B CPU | 0033 校准与全量双精度专家打包 | 实验保留 | 40 层 10240 专家，122.31 秒，双份 64 通道，单专家磁盘数据 3170304 字节 | 绑定原 Q8 清单，独立目录，适用于行布局 |
| [0036-LONG](inference-sets/records/0036-cpu-guided/README.md) | 35B CPU | 原题 3、24、31 增加至 256 token | 诊断 | 加长 3 题 Q8 10.653、导引 10.347 t/s，导引仍漏一次休息。两组均值、JSON 合格 | 定向复测保留，不并入新题速度 |
| [0036-QA](inference-sets/records/0036-cpu-guided/README.md) | 35B CPU | 三组独立核查 16 题 | 诊断 | 严格 Q8 8、导引 6、固定 8，导引新增失败 7、8、11，修复 14 | 16 题样本，内容复核和截断另列，不证明质量等价 |
| [0036-Q8](inference-sets/records/0036-cpu-guided/README.md) | 35B CPU | 全 Q8 行布局新题对照 | 诊断 | 新题 32 条输出 1197 token，10.120 t/s，30 条达到上限 | 同题同程序行布局单路对照 |
| [0036-FIX](inference-sets/records/0036-cpu-guided/README.md) | 35B CPU | 384 Q8 和 128 Q4 整模型 | 实验保留 | 10.475 t/s，比 Q8 高 3.51%，ID 3 漏一次休息，19 未按要求使用中文 | 只在显式 fixed 启用，未通过质量等价 |
| [0036-GUIDE](inference-sets/records/0036-cpu-guided/README.md) | 35B CPU | 64 通道动态选精度整模型 | 实验保留 | 单路 10.324 t/s，比 Q8 高 2.02%，未达 12，首测第 3 题遗漏一次休息 | 可选 guided，需核查回答和复测收益 |
| [0035-RANDOM](inference-sets/records/0035-cpu-hybrid/README.md) | 35B CPU | 相同精度比例的随机分组与纯 Q4 对照 | 诊断 | 同预算重要度分配比随机分组误差降低 28.13% 和 18.81%，全 Q4 相对 L2 14.38% | 需更大独立校准及全模型质量测试 |
| [0035-LAYOUT](inference-sets/records/0035-cpu-hybrid/README.md) | 35B CPU | 按层、专家及验证宽度在线选行列布局 | 实验保留 | 32 题 1204 ID 同，9.768 → 10.072 t/s，P95 220.4 → 225.7 ms | 需 AIOS_CPU_LAYOUT_AUTO=1 和 0034 列缓存，非默认 |
| [0035-LONG](inference-sets/records/0035-cpu-hybrid/README.md) | 35B CPU | 同一 256 ID 长回答，两种布局策略 | 部分通过 | 256 ID 一致，9.667 → 9.414 t/s，P95 202.2 → 211.1 ms | 负载与恢复策略仍影响结论 |
| [0035-GUIDE](inference-sets/records/0035-cpu-hybrid/README.md) | 35B CPU | 由校准激活和专家权重生成小型通道预测器，提前选择 448 个通道 | 不采用 | 32 维预测保留 448，强激活召回 92.23%，相对 L2 27.99%，236.08 μs 慢于 218.99 | 只留实验代码，需更准且廉价的预测 |
| [0035-MIX](inference-sets/records/0035-cpu-hybrid/README.md) | 35B CPU | 校准通道重要度，Q8 与 Q4 分别计算 | 实验保留 | 384 或 256 个通道用 Q8，其余 Q4，载荷 −11.75% 或 −23.50%，相对 L2 5.28% 或 8.15% | 仅真实专家核，未接整模型生成 |
| [0035-JOINT](inference-sets/records/0035-cpu-hybrid/README.md) | 35B CPU | 预测器与 Q8/Q4 联合计算 | 不采用 | 384 Q8 加预测跳行 238.53 μs，相对 L2 28.40% | 误差和耗时都增加，不用于解码 |
| [0034-FIXED](inference-sets/records/0034-cpu-columns/README.md) | 35B CPU | 手动单步 MTP 与导引，原布局和列布局固定长题 | 诊断 | 178 次调用均匹配，256 ID 一致，9.554 → 9.438 t/s，−1.21% | 读取等待下降未转成生成收益，默认仍用原布局 |
| [0034-REV](inference-sets/records/0034-cpu-columns/README.md) | 35B CPU | 0034 相同 32 题反向启动，两组重新空策略 | 部分通过 | 反序 10.811 → 10.879 t/s，四组 ID 全同，合并 10.328 → 10.903 | 两轮提升幅度差异大，保留显式实验入口 |
| [0034-PACK](inference-sets/records/0034-cpu-columns/README.md) | 35B CPU | 专家 Down 预排为按列连续的 Q8 数值和 FP32 尺度 | 已采用 | 可选列缓存新增 11.25 GiB，24.429 秒生成，5.932 秒完整校验 40 层 | 本机可信主干 Q8_0，显式指定独立新目录 |
| [0034-AB](inference-sets/records/0034-cpu-columns/README.md) | 35B CPU | 同一程序原布局与列布局单路实测 | 部分通过 | 32 题 1230 ID 一致，9.886 → 10.928 t/s，P95 245.6 → 217.3 ms | 单轮混有读取与调度变化，追加反序 |
| [0034-LONG](inference-sets/records/0034-cpu-columns/README.md) | 35B CPU | 列布局重启长回答回归 | 部分通过 | 256 ID 一致，历史恢复 Combined 与 Chain，9.747 → 8.974 t/s，P95 221.1 → 232.3 ms | 不能作为普遍提速依据，追加固定策略对照 |
| [0033-THRESH](inference-sets/records/0033-cpu-sparse/README.md) | 35B CPU | 以激活绝对值均值的 1/32 到 1/4 作阈值，免排序 | 诊断 | 最快阈值 208.32 μs、相对 L2 0.232%，保留所有列 204.61 μs | 先测列布局的整机收益，未合入 |
| [0033-ACTIVE](inference-sets/records/0033-cpu-sparse/README.md) | 35B CPU | 按真实中间激活保留 448 和 384 通道，按列计算 down | 诊断 | Top448 和 Top384 相对 L2 0.927% 和 3.167%，均慢于按列全保留 | 另测免排序阈值 |
| [0033-ZERO](inference-sets/records/0033-cpu-sparse/README.md) | 35B CPU | 40 层全部路由专家 Q8 精确零和结构零扫描 | 诊断 | 350.23 亿 Q8 数值中零占 0.790%，专家矩阵无全零行列或块 | 仅主干 Q8，勿按路由比例判断权重稀疏度 |
| [0033-MASK](inference-sets/records/0033-cpu-sparse/README.md) | 35B CPU | 按 32 个权重位图无损打包再展开 | 不采用 | 160 组无损解压一致，体积增加 11.04% | 更高零密度时再试 |
| [0033-DENSE](inference-sets/records/0033-cpu-sparse/README.md) | 35B CPU | 专家 FFN 按通道能量压至 448 和 384 宽度 | 不采用 | 448 和 384 宽专家核分别快 11.96% 和 33.77%，相对 L2 39.72% 和 56.13% | 误差过大，未接入推理 |
| [0033-SWITCH](inference-sets/records/0033-cpu-switch/README.md) | 35B CPU | 保持阶段按短窗口调整预测深度 | 实验保留 | 32 题延伸 15 次回落 13 次，重启 2 次延伸 2 次回落 | 仅 MTP 自动模式保持期，复查相同起点 |
| [0033-OVERLAP](inference-sets/records/0033-cpu-switch/README.md) | 35B CPU | 先发起缺失专家读取，再批量计算共享专家 | 实验保留 | 联合对照等待 12.602 → 12.256 ms，长题 9.285 → 9.858 ms | 需隔离读取和选型影响 |
| [0033-AB](inference-sets/records/0033-cpu-switch/README.md) | 35B CPU | 快速复评和读取重叠，单路新题 | 部分通过 | 1248 ID 一致，9.898 → 10.253 t/s，P95 233.045 → 232.387 ms | 新题单轮，需反序复测 |
| [0033-LONG](inference-sets/records/0033-cpu-switch/README.md) | 35B CPU | 重启策略后长回答回归 | 部分通过 | 重启 256 ID 一致，9.506 → 9.505 t/s，P95 226.8 → 216.8 ms | 历史起点不同，未证实稳定收益 |
| [0032-LONG](inference-sets/records/0032-cpu-latency/README.md) | 35B CPU | 重启后复用策略，固定 256 token 长回答 | 部分通过 | 重启均命中，256 ID 一致，9.627 → 8.918 t/s，间隔 P95 189.6 → 238.0 ms | 负载切换应提前复核保留策略 |
| [0032-BUDGET](inference-sets/records/0032-cpu-latency/README.md) | 35B CPU | 按条件命中率伸缩预测链 | 实验保留 | 32 题按命中率截短 4 次，重启长题 15 次，均逐 ID 一致 | 自动模式 Chain 和 Combined，复查跨负载切换 |
| [0032-TAIL](inference-sets/records/0032-cpu-latency/README.md) | 35B CPU | 调度加入超时成本 | 实验保留 | 240 ms 软目标，32 题截短 78 次，间隔 P95 213.1 → 219.6 ms | AIOS_CPU_LATENCY_MS=0 可关闭延迟项，不能保证时限 |
| [0032-SHARE](inference-sets/records/0032-cpu-latency/README.md) | 35B CPU | 最多五位置共享专家矩阵 | 实验保留 | 第三位置起复用 18708 次，等待 12.531 → 13.182 ms/输出 | 单路同题联合结果，需相同路由轨迹复测 |
| [0032-DEEP](inference-sets/records/0032-cpu-latency/README.md) | 35B CPU | 固定数列深链回归 | 诊断 | 128 ID 一致，14.199 → 13.569 t/s，间隔 P95 292.7 → 213.2 ms | 高可预测数列需权衡停顿和吞吐 |
| [0032-AB](inference-sets/records/0032-cpu-latency/README.md) | 35B CPU | 动态深度、延迟与共享联合单路对照 | 部分通过 | 1248 ID 一致，9.652 → 10.185 t/s，26/32 题更快，超 240 ms 从 26 增至 30 次 | 可选自动模式，未达 10.5，需隔离策略选择影响 |
| [0031-DEEP](inference-sets/records/0031-cpu-reuse/README.md) | 35B CPU | 高可预测序列的五位置验证 | 诊断 | 数列 128 ID 与无预测一致，两组四步各 14 次全中 | 高重复序列不代表正常问答 |
| [0031-CACHE](inference-sets/records/0031-cpu-reuse/README.md) | 35B CPU | 按模型和硬件持久化策略与进度 | 部分通过 | 重启 history=true，复用 Combined，进度 244，校验异常重新探测 | 仅自动模式，策略与请求状态分离 |
| [0031-PROBE](inference-sets/records/0031-cpu-reuse/README.md) | 35B CPU | 六次探测与延长保持 | 部分通过 | 252/700→84/670→42/581，重启占 7.23% | 短请求可能主要处于试跑 |
| [0031-CHAIN](inference-sets/records/0031-cpu-reuse/README.md) | 35B CPU | 递归三至四步 MTP，五位置验证 | 部分通过 | 1210 ID 一致，首次三步 20 次，四步 41 次中全中 21、部分 17、全拒 3 | 默认自动路径上限 4，注意尾延迟和状态备份 |
| [0031-READ](inference-sets/records/0031-cpu-reuse/README.md) | 35B CPU | 复用读通道滚动预取下一位置 | 实验保留 | 数列等待读取 5.551→4.418 ms，长题 8.455→8.531 ms | 保持原 24 读线程，普通任务收益未定 |
| [0031-GGUF](inference-sets/records/0031-cpu-reuse/README.md) | 0.6B/4B CPU | GGUF 跨进程策略复用 | 部分通过 | 各两进程 96 ID 一致，重启均命中，恢复 1/7 步上限 | 固定题验证，不推断吞吐 |
| [0031-AB](inference-sets/records/0031-cpu-reuse/README.md) | 35B CPU | 0030 冻结版与本版首次、复用对照 | 实验保留 | 1210 ID 一致，单路 9.390→10.154→10.239 t/s | P95 间隔 246→322 ms，未证实稳定收益 |
| [0030-REPEAT](inference-sets/records/0030-cpu-scheduler/README.md) | 35B CPU | 复核首轮异常等待 | 实验保留 | 同程序复测 1214 ID 一致，9.776→10.004，+2.33% | 超长等待未复现，P95 间隔 206→236 ms，待反序 |
| [0030-LONG](inference-sets/records/0030-cpu-scheduler/README.md) | 35B CPU | 单题 256 ID 调度回退 | 诊断 | 本版 256 ID 与 0029 相同，9.389→9.428 t/s | 单题选中 Joint，差异小 |
| [0030-SCHED](inference-sets/records/0030-cpu-scheduler/README.md) | 通用 CPU | 按已确认 token 墙钟代价轮测与回退 | 实验保留 | 主库按确认耗时轮测，三轮 Combined→Native→Native | AIOS_CPU_AUTO=1，长尾变差，默认关 |
| [0030-CHAIN](inference-sets/records/0030-cpu-scheduler/README.md) | 35B CPU | 两步 MTP 三位置验证与双边界回退 | 部分通过 | 两步 116 次，全中 83、部分 22、全拒 11，输出一致 | 递归 MTP 可选，未分离净收益 |
| [0030-SHARE](inference-sets/records/0030-cpu-scheduler/README.md) | 35B CPU | 相邻位置相交专家共用 Q8 行 | 部分通过 | 复测两位置共用 25506 次专家投影，逐 ID 一致 | 仅相邻前两个路由交集，未测独立收益 |
| [0030-VOTE](inference-sets/records/0030-cpu-scheduler/README.md) | 35B CPU | MTP 和小导引联合置信度 | 实验保留 | 93 次导引候选，参与 15 次均获确认 | 与 MTP 重叠，未证明独立提速 |
| [0030-KV](inference-sets/records/0030-cpu-scheduler/README.md) | 35B CPU | 按显式 FP16 设置运行调度器，历史回归 | 诊断 | 自动调度 FP16/FP32 固定两题 80 ID 均与 0029 一致 | 仅精度探针，未作为默认 |
| [0030-GGUF](inference-sets/records/0030-cpu-scheduler/README.md) | 0.6B 和 4B CPU | 动态选择贪心、短草稿、长链 | 部分通过 | 0.6B 和 4B 各 96 ID 一致，均完成一次选优 | 仅验证通路，未证明吞吐收益 |
| [0030-AB](inference-sets/records/0030-cpu-scheduler/README.md) | 35B CPU | 0030 原生 MTP+公共头对照自动调度，32 题单路 | 诊断 | 1214 ID 一致，首轮 9.776→0.906 t/s，题号 10 等待 1179.5 秒 | 保留整轮证据，单列 REPEAT |
| [CORE-LONG](records/cpu-common-20261218/README.md) | 35B CPU Q8_0 | 交付程序，仅公共头与原生 MTP | 诊断 | 最终程序 256 ID 与 0028 相同，255 步 8.893 t/s | 单长题未到 10.5 或 15 |
| [CORE-EXPAND](records/cpu-common-20261218/README.md) | 通用 CPU Q4 FFN | 按稠密层形状选择解包缓存、分块和流式融合 | 实验保留 | 全宽度核检查及两种 GGUF 各 96 ID 通过 | 默认关闭，需权衡常驻内存 |
| [0029-HEADER](inference-sets/records/0029-cpu-common/README.md) | Qwen4-35B-A3B Q8_0 CPU | 同轮主库回归仅保留公共模板与原生 MTP | 部分通过 | 32 题首字全部提前，4.686→2.759 秒，1225 ID 一致 | 10.143 t/s，整轮少 23.38%，连续问答可选 |
| [CORE-ROUTE](records/cpu-common-20261218/README.md) | Qwen4-35B-A3B Q8_0 CPU | 以复用距离优化各层专家缓存预算 | 诊断 | 256 ID 相同，重分配 136 槽，9.129→9.247 | 未命中减少 143，波动大于收益，默认关闭 |
| [0029](inference-sets/records/0029-cpu-common/README.md) | Qwen4-35B-A3B Q8_0 CPU | 合并主库、导引、矩阵调度、预重排、模板缓存，88 槽 | 实验保留 | 1225 ID 一致，10.190→9.055，首字中位 4.686→3.234 秒 | 整轮省 13.8%，解码退步 11.14%，组合默认关 |
| [0029-LONG](inference-sets/records/0029-cpu-common/README.md) | Qwen4-35B-A3B Q8_0 CPU | 主库 256 token 固定题 | 诊断 | 256 ID 相同，历史 8.555→9.425 t/s | 单题不作稳态达标证据 |
| [CORE-TILES](records/cpu-common-20261218/README.md) | 通用 CPU 与 Qwen4-35B-A3B | Q4/Q6 VNNI 分块、共享、融合、分派 | 实验保留 | 主库 Q4/Q6 在线择核与共享，0.6B 及 4B 各 96 ID 一致 | 仅原生宽并发路径，未证实单路提速 |
| [CORE-GUIDE](records/cpu-common-20261218/README.md) | 通用 CPU 与 Qwen4-35B-A3B | 模型专属隐藏状态导引训练与加载 | 实验保留 | 三模型均已训练，35B 为 73164 字节，30/46 接受 | 逐 ID 验证，无独立净加速证据 |
| [CORE-PREFIX](records/cpu-common-20261218/README.md) | 通用 CPU 与 Qwen4-35B-A3B | 公共前缀完整状态快照 | 部分通过 | 0029 复用 465 个位置，32 题首字全更早 | 每个请求只恢复公共头，后续解码未提速 |
| [CORE-STATE](records/cpu-common-20261218/README.md) | 通用 CPU 与 Qwen4-35B-A3B | 混合精度 KV 与回退 | 诊断 | FP16 KV 固定两题 80 ID 同 FP32 | 样本不足，保留 FP32 默认 |
| [CORE-POLICY](records/cpu-common-20261218/README.md) | 通用 CPU 与 Qwen4-35B-A3B | Q8 双位置、调度与动态验证 | 实验保留 | 主库 238 个键、40960 行草稿重排，0029 整组退步 11.14% | 分开控制，回退至原生 MTP 阈值 |
| [0028-BA](inference-sets/records/0028-qwen4-mtp/README.md) | Qwen4-35B-A3B Q8_0 CPU | 同 0028 反序 MTP 开→关 | 实验保留 | [反序](inference-sets/records/0028-qwen4-mtp/reverse/compare.json) 8.235 → 10.233，31/32 提速，1221 ID 一致。合计 8.264 → 10.199 | 显式 AIOS_Q4_MTP。固定 256 token 仅 8.555，p95 变长 |
| [0028](inference-sets/records/0028-qwen4-mtp/README.md) | Qwen4-35B-A3B Q8_0 CPU | 88 槽，同版 AIOS_Q4_MTP 开关，双位置验证，置信度 1.5 | 实验保留 | [逐题](inference-sets/records/0028-qwen4-mtp/compare.json) 8.292 → 10.165，1221 ID 一致，p95 157 → 193 ms | 仅本次串行平均，检查反序复现 |
| [PAIR-PIPE](records/qwen4-pair-20261218/README.md) | Qwen4-35B-A3B Q8_0 CPU | 第二位置真路由提前读、并行备份 | 诊断 | [同版回归](records/qwen4-pair-20261218/plain-check.json) 8.041 → 8.555，77/104 接受，256 ID 全对 | 仅一次，需新题验证 |
| [PAIR-SPEC](records/qwen4-pair-20261218/README.md) | Qwen4-35B-A3B Q8_0 CPU | MTP 限词表加置信度，双位置验证及拒绝回退 | 诊断 | [自由生成](records/qwen4-pair-20261218/spec.txt) 77/104，256 ID 全对，8.127 t/s，低于历史 8.520 | 预读等待高，改测第二位置精确调度 |
| [PAIR-MTP](records/qwen4-pair-20261218/README.md) | Qwen4-35B-A3B Q8_0 CPU | 原生单层 MTP 逐位置预测 | 诊断 | 全词表 143/255，均值 16.05 ms，按成功跳两步重算 90/165 | 全量盲猜未过门槛，改试限制草稿词表和置信度筛选 |
| [PAIR-MV](records/qwen4-pair-20261218/README.md) | Qwen4-35B-A3B Q8_0 CPU | 两向量共用权重读取，8 线程 | 诊断 | 12 轮平均两次独立投影 → 共享，输出层 23.75 → 12.44 ms，QKV 5.23 → 3.79 ms，逐位一致 | [原始日志](records/qwen4-pair-20261218/mv.txt)，仅用于已知两个输入的场景 |
| [PAIR-TRACE](records/qwen4-pair-20261218/README.md) | Qwen4-35B-A3B Q8_0 CPU | 0027 固定轨迹两位置回放 | 诊断 | 256 个 ID 一致，127 对均值 234.928 → 173.190 ms | 零成本草稿也需命中 73.19% 才能达标，继续测 MTP |
| [0027](inference-sets/records/0027-qwen4-io/README.md) | Qwen4-35B-A3B Q8_0 CPU | 8 线程 88 槽，复用缓冲、直接读、top8 预取、并行循环、AVX-512，a850a6703f9e 对 51bceef8a2d5 | 部分通过 | [32 题](inference-sets/0027-2f2fd13227c49d0a.tsv)，[对照](inference-sets/records/0027-qwen4-io/compare.json) 5.329 → 8.409，+57.8%，全部输出一致，工作集 8.38 → 13.35 GiB | 保留实验例程，88 槽显式启用。未达 10，单消除等待仍不足，下一步验证多位置权重复用 |
| [0027-LONG](inference-sets/records/0027-qwen4-io/long-check.json) | Qwen4-35B-A3B Q8_0 CPU | 8 线程 88 槽，直接读取和预取，复测 0026 固定题 | 部分通过 | [256 token](inference-sets/records/0027-qwen4-io/sustained.txt) 逐 ID 和停止一致，5.173 → 8.520，+64.7% | 仅验证本次单路连续生成，未达 10，内存占用上升 |
| [IO-5](records/qwen4-io-20261218/diag5.txt) | Qwen4-35B-A3B Q8_0 CPU | 8 线程、88 槽，top8 中预取至多两个，延后等待，融合门控 | 诊断 | 固定题 40 个 ID 与 IO-2 至 IO-4 一致，8.27 token/s，首字 5.30 秒 | [调试条件](records/qwen4-io-20261218/README.md)，组合转入 0027 验证 |
| [IO-4](records/qwen4-io-20261218/diag4.txt) | Qwen4-35B-A3B Q8_0 CPU | AIOS_Q4_THREADS=12 对 8 线程，预取开 | 诊断 | 同题同 40 个 ID，解码 8.1400 → 8.1952，进程 CPU 时间 51.015 → 71.015 秒 | 额外 CPU 成本高，暂留 8 线程。单题不作选型验收 |
| [IO-3](records/qwen4-io-20261218/diag3.txt) | Qwen4-35B-A3B Q8_0 CPU | 注意力前 top7 预取最多 2 个缺失专家 | 诊断 | 同题 40 个 ID 一致，解码 8.1400，首字 5.07 秒，较 IO-2 首字变慢 | [调试中](records/qwen4-io-20261218/README.md)，独立新题与反序复测后再判断 |
| [IO-2](records/qwen4-io-20261218/diag2.txt) | Qwen4-35B-A3B Q8_0 CPU | 循环状态并行、缺失专家分行、top8 预测不开预取 | 诊断 | 固定下雨题生成 40 个 token，解码 7.2574，首字 4.79 秒 | 仅作 IO-3 的调试对照，题目不同于 IO-1 |
| [IO-1](records/qwen4-io-20261218/diag1.txt) | Qwen4-35B-A3B Q8_0 CPU | 8 线程、80 槽、缓冲复用、异步直接读取、AVX-512 | 诊断 | 1+1 冒烟题与 0026 修正后 12 个 ID 一致，解码 6.6137 | 同时改了多项，早期逐版摘要未留，不能分摊算法收益 |
| [0026](inference-sets/records/0026-qwen4-q8/summary.json) | Qwen4-35B-A3B Q8_0 CPU DDR + 文件 | 8 线程，每层缓存 48 专家，BF16 查表，MTP 关 | 部分通过 | 32 题解码 5.247，首字中位 8.42 秒，峰值 8.38 GiB。[256 token](inference-sets/records/0026-qwen4-q8/sustained.txt) 5.173。每步 190.58 ms，分配与读取合计指标 79.09 ms，包含文件缓存，无法单独归因 SSD | [下一步](inference-sets/records/0026-qwen4-q8/README.md)先分开分配与读计时、复用缓冲，验证对齐再测预取和 MTP |
| [0026-GATE](inference-sets/records/0026-qwen4-q8/README.md) | Qwen4-35B-A3B Q8_0 CPU | 线性注意力输出门 SiLU → sigmoid | 已修复 | 原 4B 入口拒绝权重。独立例程初版[乱码](inference-sets/records/0026-qwen4-q8/chat1.txt)，按模型配置修正后[回答 2](inference-sets/records/0026-qwen4-q8/chat2.txt)。仅冒烟通过 | 保留 sigmoid。更换模型先读 output_gate_type，不能照搬激活函数 |
| [0025-06](inference-sets/records/0025-cpu-tiles/transfer-summary.json) | Qwen3-0.6B Q4_K_M CPU DDR | GenericModel，TILE_MODE 关闭 off / 形状 shape / 在线 learn | 实验保留 | 单/8/48/64 路关闭 94.27/303.67/497.63/515.94，形状 91.28/303.92/529.22/563.91，在线 92.46/308.24/535.48/565.18。2528 条对照一致，只有两轮 | [高并发候选](../../tools/cpu-tiles/README.md)。低并发未触发，勿当作减速证据。固定长度生成，遇 EOS 也继续 |
| [0025-A](inference-sets/records/0025-cpu-tiles/fresh-summary.json) | Qwen3-4B Q4_K_M CPU DDR | ROUTE_MAP 逐层选核 A 对 main，TILE_MODE=shape / learn | 实验保留 | 单/4/8/48/64 路 A 为 26.51/69.76/108.61/161.41/162.40，main 前三档 21.57/59.53/98.88。形状 B 保留多数收益，在线 C 单路 26.55 但 8 路较 A −3.44% | [保留 A](../../tools/cpu-tiles/README.md)。跨模型优先 B，C 需降低探索成本。main 最多 8 路 |
| [0025-S](inference-sets/records/0025-cpu-tiles/report.html) | Qwen3-4B Q4_K_M CPU DDR | TILE_MODE=share / joint，寄存器和缓存临时解包共享 | 不采用 | 64 路估算解包少 43.96%，强制共享全程较 B −5.46%，四轮全输。临时数组成本是推测，没测寄存器溢出。可选共享也未稳定胜 A | 仅在改变数据布局或能直接确认访存代价后复查 |
| [0025-F](inference-sets/records/0025-cpu-tiles/fresh-summary.json) | Qwen3-4B Q4_K_M CPU | TILE_MODE=att / ffn / shape，注意力与 FFN 拆分 | 实验保留 | 64 路满槽，相对同程序关闭新策略，仅注意力 +4.33%，仅 FFN +10.56%，两项 +12.13%。满槽和全程不同 | 优先 FFN，不能相加。4 路组合 −0.52% 需单查 |
| [0024](inference-sets/records/0024-cpu-route/fresh-summary.json) | Qwen3-4B Q4_K_M CPU | ROUTE_MAP 逐层逐矩阵动态内核，route 对 flow 和 lean | 实验保留 | 全程单路 26.61，48/64 路满槽较 flow +11.82%/+11.73%，各胜四轮。8 路满槽较 lean −0.34% | [作为 A 基线](../../tools/cpu-route/README.md)。表绑定矩阵布局，换模型看 0025 |
| [0023-C](inference-sets/records/0023-cpu-pipe/fresh-summary.json) | Qwen3-4B Q4_K_M CPU DDR | FFN_PIPE=cache / all，Q4 常驻解包缓存 | 不采用 | 单路 flow 23.29 → cache 17.43，常驻额外 1068.75 MiB，三项全开各档均慢于 flow | 不默认全开。只有减少额外读写或改变缓存布局才值得再试 |
| [0023-D](inference-sets/records/0023-cpu-pipe/report.html) | Qwen3-4B Q4_K_M CPU | FFN_PIPE=dynamic / stream / lean，动态分块和流式融合 | 实验保留 | 流式单路 24.75、8 路 101.15。动态 64 路 144.18。相对 flow 的优势在反序轮不稳，组合单路 23.13 | [分档选核](../../tools/cpu-pipe/README.md)，见 0024 |
| [0022](inference-sets/records/0022-cpu-ffn/fresh-summary.json) | Qwen3-4B Q4_K_M CPU | FFN Gate Up Down 跨请求复用、共享解包和调度 fast / flow | 实验保留 | 持续 8 路新题 main 94.09、pick 92.91、flow 99.69，较 main +5.96%。48/64 路较上版 −0.11%/+0.56%。Q6 有顺序波动 | [沿用 flow 对照](../../tools/cpu-ffn/README.md)。不把调度收益全归给内核 |
| [0021](inference-sets/records/0021-cpu-share/holdout-summary.json) | Qwen3-4B Q4_K_M CPU | pick 恢复输入配额、条件预测和共享词表 | 部分通过 | 固定 8 路较 main +7.88%，新题持续 8 路 −2.37%。持续 4 路 +13.70%，48/64 路较旧 dev +13.03%/+14.30% | [保留高并发对照](../../tools/cpu-share/README.md)，8 路不得用固定题宣称修复，见 0022 |
| [0020](inference-sets/records/0020-cpu-share/summary.json) | Qwen3-4B Q4_K_M CPU | opt / tune，合并 K/V 展开、压低多路预测和共享词表 | 不采用 | opt 没有稳定改善，tune 新题 4 路 54.26，旧 dev 62.46。统一限制使能受益的混合长度预测机会减少 | [改条件式 pick](../../tools/cpu-share/README.md)，另出 0021 |
| [0019](inference-sets/records/0019-cpu-load-high/summary.json) | Qwen3-4B Q4_K_M CPU | 持续补位、计算宽度、预测链长 1/3/7 | 不采用 | 48 路宽 64 短链两轮 +3.13%/−0.74%。24 路长链少 23 次前向，计算位置 5577 → 6678，吞吐 −13.08% | 只有减少实际计算位置或提高接受率后再扩长链 |
| [0018](inference-sets/records/0018-cpu-load/summary.json) | Qwen3-4B Q4_K_M CPU | 8 至 64 路动态宽度、持续补入 | 实验保留 | 128 请求同宽 8/48/64 路 93.61/128.70/128.08，首字 P95 为 0.55/4.64/9.73 秒。扩容牺牲延迟 | [比较同档和同队列](../../tools/cpu-load/README.md)，37.49% 是对本轮 8 路，不能当作对 main 的提升 |
| [0017](inference-sets/records/0017-cpu-chain/summary.json) | Qwen3-4B Q4_K_M CPU | CHAIN=1 整条预测链计价 | 部分通过 | 相对 0015 单/2/4/8 路和混合少 16/24/10/4/6 次前向，吞吐 +2.06%/+4.24%/+1.53%/+3.49%/−0.73%。仅 2 路配对区间全正 | [保留 2 路研究](../../tools/cpu-chain/README.md)。8 路同时活跃阶段未省前向 |
| [0016](inference-sets/records/0016-cpu-consensus/summary.json) | Qwen3-4B Q4_K_M CPU | 首猜多数投票替换动态预测 | 不采用 | 首猜替换 38 次、命中 19 次，净多采纳 5 个。单路 22.566 → 22.584，混合 40.262 → 40.468，不足以证明稳定收益 | [沿用上版](../../tools/cpu-consensus/README.md)，有更强置信度筛选再试 |
| [0015](inference-sets/records/0015-hidden-backends/report.html) | Qwen3-4B Q4_K_M CPU GPU Packed Tensor | HEAD_MODE=adaptive 隐藏状态动态候选 | 实验保留 | 首测单路 CPU/Packed/Tensor +22.47%/+6.09%/+13.67%，混合 −2.18%/−0.15%/+2.54%。CPU 交替单路 +12.88% | [限单路研究](../AIOS-Qwen3-hidden-backends-20261217.md)，混合不稳，Packed 还要检查输出间隔 |
| [0014](inference-sets/records/0014-hidden-heads/results.json) | Qwen3-4B Q4_K_M GPU Tensor | 隐藏状态近邻预测独立复验 | 不采用 | 单路 +2.88%，混合 −0.50%，复验没有重现 0013 的幅度 | [改动态候选](../AIOS-Qwen3-hidden-heads-20261217.md)，不把首测外推 |
| [0013](inference-sets/records/0013-hidden-heads/results.json) | Qwen3-4B Q4_K_M GPU Tensor | 隐藏状态复用、近邻最多七步 | 实验保留 | 单路 +14.46%，混合 +5.93%。首测不足以证明可泛化 | 见 0014 独立题集，未改默认 |
| [0012](inference-sets/records/0012-tensor-branch/results.json) | Qwen3-4B Q4_K_M GPU Tensor | 推测解码第二分支，18 层 | 不采用 | 关闭预测 111.84，原方案 153.25，第二分支 109.87。输出一致，新增分支没有抵消成本 | [保留原推测](../AIOS-Qwen3-tensor-branch-20261217.md)，更便宜的分支再试 |
| [0011](inference-sets/records/0011-route/results.json) | Qwen3-4B Q4_K_M CPU | 第 2 层动态预测、分组加载和按需补算 | 不采用 | 输出一致，权重少 117.57 KiB，表项多 132.07 KiB，Gate/Up 耗时 +12.36%，中位 40.66 → 38.69 | [暂停此布局](../AIOS-Qwen3-route-20261216.md)，索引与补算成本真正下降后再试 |
| [0010](inference-sets/records/0010-cluster/results.json) | Qwen3-4B Q4_K_M CPU | 神经元共同激活聚类、权重重排和静态跳算 | 不采用 | 完整重排投影访问量不变，吞吐 −1.96%。跳算两档仅 +1.13%/+1.33%，分别改变 32 题中的 16 题和 30 题 | [同输出要求下排除](../AIOS-Qwen3-cluster-20261216.md)，需要可验证的跳过条件 |
| [0009](inference-sets/records/0009-ffn/single-results.json) | Qwen3-4B Q4_K_M CPU | 36 层 FFN 神经元激活和消融 | 诊断 | 屏蔽末层 2290 / 7640 号分别改变 17 / 0 题。局部样本零变化无法证明安全删除 | [只用于选取候选](../AIOS-Qwen3-FFN-20261216.md)，需独立留出集 |
| [0008](inference-sets/records/0008-final-cpu.txt) | Qwen3-4B Q4_K_M CPU | 最终版与调度拆分、隔离重编译 | 回退 | [反序合并](inference-sets/records/0008-reverse-cpu.txt) 47.11 → 46.36。[拆分](inference-sets/records/0008-isolated.txt) −3.13%。[同二进制](inference-sets/records/0008-uniform.txt)不能当独立改动 | [重编](inference-sets/records/0008-matched.txt)吞吐近同、首字仍退。原因未定，保留上轮控制台 |
| [0007](inference-sets/records/0007-final-tensor.txt) | Qwen3-4B Q4_K_M GPU Tensor | 共享接口最终版 | 诊断 | 335.23 → 338.43，但首字 P95 +8.1%，8 路 −0.6% | 维持计算策略，不认定稳定提速 |
| [0006](inference-sets/records/0006-final-packed.txt) | Qwen3-4B Q4_K_M GPU Packed | 设备 KV + 模板复用最终组合 | 已采用 | 187.50 → 193.63，首字中位 223.57 → 175.37 ms，前向 542 → 530，间隔 P95 基本持平 | [保留组合](../AIOS-Qwen-workloads-20261216.md)，预算不足时回退模板计算 |
| [0005](inference-sets/records/0005-workers.txt) | Qwen3-4B Q4_K_M CPU | 小任务缩小唤醒组 | 回退 | 首字快 4.19%，单路 23.26 → 20.13，整套 50.12 → 48.55 | 保留原线程池。唤醒开销有新证据后再改 |
| [0004](inference-sets/records/0004-tensor.txt) | Qwen3-4B Q4_K_M GPU Tensor | 共享模板接口影响 | 诊断 | 首测 344.18 → 336.61，[倒序重编](inference-sets/records/0004-reverse-tensor.txt) 335.05 → 335.21，未复现 | 不归因于接口，见 0007 新题 |
| [0003](inference-sets/records/0003-spare.txt) | Qwen3-4B Q4_K_M GPU Packed | 重新分配预填充剩余位置 | 回退 | 8 路 +1.65%，单/2/4 路 −0.22%/−0.83%/−0.61% | 不全局开启，先能区分负载 |
| [0002](inference-sets/records/0002-prefix.txt) | Qwen3-4B Q4_K_M GPU Packed | 固定三 token 模板前缀复用 | 已采用 | 首字 233.97 → 189.78 ms，182.83 → 188.39，间隔 P95 略增 | 只共享固定模板，私有页按工作区隔离 |
| [0001](inference-sets/records/0001-mem.txt) | Qwen3-4B Q4_K_M GPU Packed | 移除闲置主机 KV | 已采用 | 省 144 MiB 数组，[正反序合计](inference-sets/records/0001-mem2.txt) 184.79 → 184.30。保留理由是节省内存 | 不计速度收益，组合效果看 0006 |
| [MAIN](records/cpu-main-replay-20261217/summary.json) | Qwen3-4B Q4_K_M CPU | 0018 对历史 main d05af3d 固定题 | 诊断 | 天空 +5.05%，4/8 路 −6.03%/−3.67%。跨日条件未控制 | [同场复查](../../tools/cpu-main-replay/README.md)，以 0020–0022 的相同负载为准 |
| [POWER](records/sky-power-20261217/results.json) | Qwen3-4B Q4_K_M CPU DDR5-5200 | 内存带宽、功耗、缓存和大数组争用 | 诊断 | 4/8/12 核顺序读 47.19/46.75/46.93 GB/s。监测下天空基线 21.54，两核读小数组 21.11，大数组 10.46，额外流量显著影响吞吐 | [历史根因未定](../../tools/sky-power/README.md)。换内存、控制器计数可用或负载改变再查 |
| [FIVE](records/sky-five-20261217/00-auto.log) | Qwen3-4B Q4_K_M CPU DDR | 五项全开 AIOS_CPU_THREADS=12 AIOS_CPU_REPACK=1 AIOS_CPU_FORECAST=3 AIOS_PINNED=1 AVX-512 VNNI 绑核、按批分核、重排和推测解码 | 已采用 | 固定天空题历史环境 22.929，main 23.241，实验副本 22.650，额外隐藏状态预测 22.244。五项已核实，未分离单项贡献 | [按运行日志确认](../../tools/sky-diagnosis/README.md)，不能只看环境变量 |
| [SKY](records/sky-replay-20261217/result.json) | Qwen3-4B Q4_K_M CPU | 天空题 27.199 复跑，隐藏预测关/开 | 未复现 | 原程序 22.215，交替关/开 21.297/21.894，输出匹配。历史差距原因未确定 | [固定题证据](../../tools/sky-replay/README.md)。无同时间段硬件记录不能重建原条件 |

### 12 月 16 日单项开关

下面各项按[当时冻结的程序](../AIOS-Qwen-host-20261216.md)分别对照。编号链接到逐项报告，部分原始日志只保存在本机 output 目录，换机器要先核对文件是否存在。

| 编号与证据 | 模型与路径 | 算法与配置 | 决定 | 实测与理由 | 复用条件或再试前提 |
| --- | --- | --- | --- | --- | --- |
| [P1](../AIOS-Qwen-host-tuning-20261216.md) | Qwen3-4B Q4_K_M GPU Packed | 输出归一化和选取留在 GPU | 已采用 | 减少隐藏态往返，8 路 324.32 → 329.24 | 保持 CPU 求和顺序，重新验证换精度的输出 |
| [P2](../AIOS-Qwen-host-tuning-20261216.md) | Qwen3-4B Q4_K_M GPU Packed | 预填充扩到 16 | 回退 | 8 路前向 82 → 73，首字慢 4.9%，间隔 P95 +5.7% | 前向变少不足以证明提速 |
| [P3](../AIOS-Qwen-host-tuning-20261216.md) | Qwen3-4B Q4_K_M GPU Packed | Q4 流式读取 | 回退 | 8 路吞吐 −1.1%，首字慢 1.5% | 换内核或布局后复查 |
| [P4](../AIOS-Qwen-host-tuning-20261216.md) | Qwen3-4B Q4_K_M GPU Packed | 四位置预测 | 回退 | 天空前向 65 → 52，摘要吞吐 −8%，间隔 P95 +49% | 候选质量或验证成本改变再试 |
| [T1](../AIOS-Qwen-host-tuning-20261216.md) | Qwen3-4B Q4_K_M GPU Tensor | 重分空闲预测位置 | 回退 | 4 路 +1%，2 路 −0.3% | 需按并发限制 |
| [T2](../AIOS-Qwen-host-tuning-20261216.md) | Qwen3-4B Q4_K_M GPU Tensor | 低并发扩大预测窗口 | 回退 | 2 路 −9%，间隔 P95 +26.8% | 验证成本下降后再试 |
| [T3](../AIOS-Qwen-host-tuning-20261216.md) | Qwen3-4B Q4_K_M GPU Tensor | 扩大 CUDA Graph 覆盖 | 回退 | 单路中位 +7.6% 但对照自身波动大，4 路 −0.2% | 先控制基线漂移 |
| [T4](../AIOS-Qwen-host-tuning-20261216.md) | Qwen3-4B Q4_K_M GPU Tensor | ask 控制台使用设备 KV | 已采用 | 移除 144 MiB 闲置主机数组，私有峰值 3319.93 → 3172.70 MiB，常规总时间持平 | 保留内存收益，不外推为显存节约 |
| [C1](../AIOS-Qwen-host-tuning-20261216.md) | Qwen3-4B Q4_K_M CPU | Q6 合并 5–8 位置 | 回退 | 8 路吞吐 −15.2%，间隔 P95 +37.7% | 不要仅凭位置数合并 |
| [C2](../AIOS-Qwen-host-tuning-20261216.md) | Qwen3-4B Q4_K_M CPU | 64 位置预填充，短输入提前完成 | 已采用 | 4 路间隔 P95 +11.8%，8 路首字两次快 16.1%/18.0% | 仅限 8 路满载，保留小并发原行为 |
| [C3](../AIOS-Qwen-host-tuning-20261216.md) | Qwen3-4B Q4_K_M CPU | 四头共享 KV 转换 | 回退 | 8 路 −1.3%，限制小批后单路两题 −1.3%/−2.4% | 重做 KV 布局后再试 |
| [C4](../AIOS-Qwen-host-tuning-20261216.md) | Qwen3-4B Q4_K_M CPU | 宽预填充暂存区复用 | 回退 | 8 路首字快 3.9%，吞吐 −1.8%，间隔 P95 +11.9% | 先改善尾延迟 |
| [C5](../AIOS-Qwen-host-tuning-20261216.md) | Qwen3-4B Q4_K_M CPU | 扩大小批线程限制 | 回退 | 4 路吞吐 −1.4%，首字慢 8.7% | 保留原分核策略 |

### 更早的主机版本

以下是历史版本的主要决定，版本号只说明当时实现。旧版任务与后续正式题集不同。另见[早期并发验收](../AIOS-Qwen-concurrency.md)、[来宾 CPU 记录](../AIOS-guest-qwen.md)、[终端及独立参考对照](../../BENCHMARK.md)。[优化评审](../AIOS-Qwen-optimization-review.md)和[资源推演](../AIOS-Qwen-resource-experiment.md)中的预测值不能填入实测栏。

| 编号与证据 | 模型与路径 | 算法与配置 | 决定 | 实测与理由 | 复用条件或再试前提 |
| --- | --- | --- | --- | --- | --- |
| [HYBRID](../AIOS-Qwen-hybrid.md) | Qwen3-4B Q4_K_M CPU GPU | CUDA 按矩阵行拆分 | 历史版本 | 512 MiB 权重预算触发 CPU 回退，短算例仍答 161 | 只验证预算回退，不能推断整卡峰值或速度最优 |
| [V18](../AIOS-Qwen-tensor.md) | Qwen3-4B Q4_K_M GPU | Tensor 早期问答 | 历史版本 | 流式计数遗漏部分多字节字符 token | 普通问答以 v19 完整响应核对 |
| [V19](../AIOS-Qwen-v19.md) | Qwen3-4B Q4_K_M GPU | 输入打包复用、设备输出头 | 历史版本 | 普通 8 路 626.13，完整输出匹配外部参考 18/24 | 整体验收未通过，不能只看吞吐 |
| [V20](../AIOS-Qwen-v20.md) | Qwen3-4B Q4_K_M GPU | 混合批处理、CUDA Graph | 历史版本 | 持续补位 306 → 117 次前向，886.32 → 1242.12，首字中位变慢 | 当时保留 20p，吞吐与首字分开 |
| [V21](../AIOS-Qwen-v21.md) | Qwen3-4B Q4_K_M GPU | 历史候选按需分配 | 历史版本 | 持续补位 1286.51 → 1356.73，首字改善，全程 P95 增加 | 热重复不能当冷请求 |
| [V22](../AIOS-Qwen-v22.md) | Qwen3-4B Q4_K_M GPU | 空位验证本请求预测 | 历史版本 | 8 题依次单路 103.13 → 136.08，512 个输出 ID 一致 | 保留逐 token 验证 |
| [V23](../AIOS-Qwen-v23.md) | Qwen3-4B Q4_K_M GPU | TensorService 并发扩容 | 历史版本 | 8/48 路分批总吞吐 705.20/1569.24 | 限主机扩容，不改变默认服务容量 |
| [V24](../AIOS-Qwen-v24.md) | Qwen3-4B Q4_K_M GPU | 128 路调度 | 历史版本 | 128 路单批 1955.39，首字 P95 958.4 → 721.8 ms | 区分单批、突发和稳态 |
| [V25](../AIOS-Qwen-v25.md) | Qwen3-4B Q4_K_M GPU | FP32 单路与高并发解码 | 历史版本 | 8 题单路 133.81 → 139.89，128 路合计 2226.60 | 前后版本只按配对测试比较 |
| [V26](../AIOS-Qwen-v26.md) | Qwen3-4B Q4_K_M GPU | 权重读取、预测和内核融合 | 历史版本 | 单路配对合并 136.85 → 141.73，首轮回落 | 保留反序结果，不能只报最快轮 |
| [V27](../AIOS-Qwen-v27.md) | Qwen3-4B Q4_K_M GPU | 跨分块复用和冷启动预测 | 历史版本 | 80–128 路逻辑读取少约 46%–47%。另 40 题冷启动提案 137.06 → 134.41 | 冷启动改动回退，逻辑读取单列 |
| [V28](../AIOS-Qwen-v28.md) | Qwen3-4B Q4_K_M GPU | 混合精度 FP8、FP16 KV | 历史版本 | 格式测试通过，FP16 KV 的 8 路数字题不一致 | 不作为同精度替代，需重新对齐 |
| [V29](../AIOS-Qwen-v29.md) | Qwen3-4B Q4_K_M GPU | Q4 输出层融合 | 历史版本 | 词表临时写入少 87.5%，128 路 2392.14 → 2375.75 | 局部写入收益未转为高并发提速 |
| [V30](../AIOS-Qwen-v30.md) | Qwen3-4B Q4_K_M GPU | 固定模板复用和调度 | 历史版本 | 128 路 2365.28 → 2494.48，首字 P95 616.62 → 432.54 ms | 增加计算的单路备选分支已撤回 |
| [V31](../AIOS-Qwen-v31.md) | Qwen3-4B Q4_K_M GPU | 权重布局、单路推测 | 历史版本 | 权重少 46.76 MiB，128 题单路 139.94 → 141.28 | 固定题与多题分开 |
| [V32](../AIOS-Qwen-v32.md) | Qwen3-4B Q4_K_M GPU | QKV 合并投影和预测 | 历史版本 | 1–8 列每次前向少 72 个内核，单路两轮 +3.53%/+6.16% | 内部 8124 token 匹配，外部 8 路仍仅 18/24 |
| [V33](../AIOS-Qwen-v33.md) | Qwen3-4B Q4_K_M CPU | 从单线程改并行投影、权重复用 | 历史版本 | 同题 v32 单线程到 v33 12 线程全程 3.85 → 12.34 | 线程和实现同时变化，不作单因素归因 |
| [V44](../AIOS-Qwen-v44.md) | Qwen3-4B Q4_K_M CPU | 16 行重排、AVX-512 VNNI、FP16 KV、推测解码 | 历史版本 | 同题 12 线程 v33 到 v44 全程 12.337 → 20.491，65 → 48 次前向，采纳 16 个 | v34–44 合并效果。当前 4B 生效核对看 FIVE |
