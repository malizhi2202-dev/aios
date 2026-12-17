# CPU、Packed、Tensor 共享隐藏状态预测实验

在 dev 的 fdb3185 上运行。脚本只改 output 下的实验副本，未改原有引擎或上一轮预测库。Windows x86_64，PowerShell 7、Node.js、Rust stable GNU、NVIDIA GPU。使用仓库根目录，运行目录需为新名称。

## 重放 0015

```powershell
$run='backends-replay'
node tools/hidden-backends/build.cjs $run
./tools/hidden-backends/smoke.ps1 -Run $run
./tools/hidden-backends/run.ps1 -Run $run -SetPath docs/benchmark/inference-sets/0015-c83d0710e1ee48d5.tsv
./tools/hidden-backends/controls.ps1 -Run $run
./tools/hidden-heads/verify.ps1 -Run $run
./tools/hidden-backends/isolation.ps1 -Run $run
./tools/hidden-backends/run.ps1 -Run $run -RetryPacked3
./tools/hidden-backends/paired.ps1 -Run $run
foreach($mode in @('cpu','packed','tensor','packed3')){
    node tools/hidden-backends/summary.cjs $run $mode
    node tools/hidden-backends/diagnostics.cjs $run $mode
}
node tools/hidden-backends/check-paired.cjs $run
node tools/hidden-backends/report.cjs $run
```

首次独立测量时在程序和两份数据文件冻结后省略第一次 run.ps1 的 -SetPath，调用 tools/New-InferenceSet.cjs 生成全新题集。仅首次归档运行 `node tools/hidden-backends/archive.cjs $run`。已有记录拒绝覆盖。controls.ps1 指向 output/engine-next-1216/verified-target/workload.exe，是已有未插桩的宿主 workload。重建这份原程序时使用与 build.cjs 相同的 release、native、host 参数，记录新摘要。

## 实验设计

- 沿用 [0013 归档](../../docs/benchmark/inference-sets/records/0013-hidden-heads/) 的 heads.bin。这个文件来自 Tensor 原有 0001–0010 的 11,483 条有效记录。仅读取其归一化参数和 1,280 位符号特征，未启用线性预测头。按原训练输出扩展后继到最多 15 个，每条 64 字节，旧库的前八项逐字节核对，回答边界以无效值填充。未在 CPU 或 Packed 重新拟合。无业务文本进入静态检索库，正式测试不会学习其他请求的检索记录。
- 使用上次前向中产生当前已确认 token 的最后一行，按当前 token 分桶，异或计数找最近邻。1,280 位中相同数至少为 948、973、999、1,024、1,152 时，分别最多给 1、2、3、7、15 项。低于阈值不改原候选。同一个请求连续两次新首猜失败时，之后最多给 1 项，直到新首猜命中。所有阈值在 0015 生成前固定。速度表衡量动态策略整体，不能用于断言每个固定窗口的单独速度。
- 只在纯解码且当前无提示匹配、模式、请求内历史等高优先级候选时介入。保留基础预测已占用的位置，空余位置先均分，零头随步数轮转。CPU、Packed 和多路 Tensor 总预算为 8 个位置。只剩一路的 Tensor 允许 16 个。有效长度还受历史片段、输出余量和剩余预算限制。完整模型逐个核验，在第一个错误处纠正，保持原精度和停止逻辑。
- CPU 在两条选词路径中于原地归一化前留存输出对应的 FP32 行，最多 64 行，用位图校验。Packed 将最终选词 ID 存放到已完成归约的独立临时区，避免覆盖 d.x 中的隐藏向量。Tensor 使用原有隐藏工作区。GPU 仅在桶存在且位置可用时回读一行 10 KiB，检索在 CPU 上执行。副本仅用于此次 workload，一次前向和下一次取向量之间没有切换运行时或插入其他服务前向。嵌入通用服务之前还需处理后端共享、设备缓存票据和调度切换。
- 三个后端均通过 workload 的 UTF-8 接口跑同一套 32 题。每个进程先混合后单路，重新建立服务，各自预热。各后端独立按原版、动态、动态、原版串行启动。每轮另测一条重复请求，装载、预热、额外重复和日志写盘均不计入正式吞吐。汇总按每次正式输出数除以正式批次耗时之和，再对两次吞吐作算术平均。配对区间以题或整组为单位，先平均两次时间，再用种子 151593 重采样 10,000 次。区间只描述题目组成敏感性。
- Packed 观察到相邻 token 间隔 P95 退步，使用同一二进制预留的 cap3 在原题复测，保留独立的四次记录。CPU 为检查时间波动增加逐批交替复测。使用副本中相同的推理代码，以原子布尔量在整批请求之间切换预测开关，单个运行时、两套独立的服务和 KV。单路每四题交换先后顺序，混合每批交换，禁用额外 GPU 轮询。两组预热和重复均单列，检查所有计时以外的 ROW、TRACE 字段是否与首次记录一致。后两项均为原题补测。
- isolation.rs 用同一题集的第 1 和 3 号请求，在产生至少四个 token 后加入另一工作区请求，验证错误工作区取消被拒、正确取消成功、重复取消被拒、槽位复用、无延迟输出、跨工作区没有私有命中、同工作区有命中和重放结果一致。功能检查不计入测速，不代替完整错峰、取消时延和过载验收。

## 证据格式

每个后端目录的四个 txt 文件保留 RUN、TRACE、ROW、后端参数、执行统计，CSV 是整卡采样。CPU 未用 CUDA，整卡采样只作背景。每次计时从提交请求前开始，单次耗时包括验证和 CPU 预归一化备份。预测子计时只覆盖取行、查询和决策。GPU 记录的是取行的同步拷贝时间，CPU 记录从已留存行到查询数组的时间。CPU 和 Packed 没有 Tensor 的逻辑投影字节计数，零值表示这里没有统计，不可解释为没有访问。未测物理内存流量。

TRACE 前 17 项沿用 [上一版格式](../hidden-heads/README.md)。后面为超过旧链长度的新增位置、直接接受的新候选、CPU 行数、GPU 行数、映射字节计数变化、文件字节计数变化和 1–15 步提议次数。旧链为空时旧首猜不命中，此时 helped 含原来没有候选的位置。verified 仅统计直接接受的新链前缀，和整轮接受净增量有区别。ROW 采用 [推理题集格式](../../docs/benchmark/inference-sets/README.md)。
