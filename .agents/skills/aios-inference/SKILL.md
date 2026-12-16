---
name: aios-inference
description: 对 AIOS 的 Qwen 推理、KV 缓存、量化、并发调度、CPU 或 GPU 优化做同条件对照，核查速度、正确性及来宾适用性。
---

# AIOS 推理性能验证

先确认要改善的路径和指标。阅读 [推理引擎说明](../../../aios-inference/README.md) 和 [长短请求互扰验收](../../../AIOS-TESTING.md)。宿主机并发服务、单请求控制台、虚拟机工作台使用的路径可能不同。查清调用链和功能开关再选择基线。

## 同条件比较

### 每轮新题与永久留档

- 每次正式推理性能测试或单项优化对照都新生成几十条长短不同的真实问句，默认至少 32 条。每轮更换场景组合和任务内容，覆盖多种意图、输入长度、中英文与口语表达，包含单路、并发、长短混合、同一工作区连续请求和隔离请求。核对实际分词长度和当前接口的字节、上下文限制。固定少数样例只供冒烟和历史回归。
- 先冻结候选和基线，再出题。与历次留档做规范化去重，抽查场景差异，不能只换数字、人名或顺序。记录随机种子、生成器版本、原题、场景、请求顺序、工作区、并发度及输出上限。不得重抽挑成绩。轮内所有 A/B、预热和反向复测固定各自相同的输入与参数。下一次独立测试另出新题。
- 在仓库中按轮次追加保存完整题集，禁止覆盖或删除旧集。保留每轮首次原始结果、运行参数、模型及程序摘要、逐题 token、停止原因、首字和总耗时、间隔与资源记录以及失败证据。按场景和长短分组比较，区分冷请求、前缀命中与重复请求。修复复测沿用原集，另记新题首测成绩，不得以新集替换历史回归。性能等价对照不能代替问答质量验收。

### 执行与核对

Windows Qwen 路径优先用 [workload](../../../aios-inference/examples/workload.rs) 和 [对照工具](../../../tools/Measure-InferenceSet.ps1)。在仓库根目录指定 `-Control`、`-Candidate`、`-Model` 和 `-Mode`，将 `-OutFile` 指向 [题集目录](../../../docs/benchmark/inference-sets/) 下新的结果文件。默认调用 [生成器](../../../tools/New-InferenceSet.cjs) 新增一套。复测或历史回归才用 `-SetPath` 指定原题。其他路径按上述规则使用适配的测试入口。

1. 固定模型与分词器、参考输入与顺序、上下文、采样与输出上限、并发度、缓存冷热、硬件和构建参数。记录源码差异、二进制与模型摘要。一次聚焦一个可解释的变更。
2. 在 `aios-inference/` 按需运行 `cargo test --offline --no-default-features` 和 `cargo test --offline --all-targets --features host`。对计算等价的改动比较逐请求 token、停止原因和输出长度。近似计算或量化改动保留具体差异并评估回答质量，不用平均吞吐掩盖错误。
3. 适用 NVIDIA 宿主机和兼容的 scale 二进制时，可从仓库根目录用 [对比脚本](../../../tools/Compare-AiosDecode.ps1)。先核对 nvidia-smi、参考集长度和下列参数。指定全新的输出目录，不让两份二进制争用设备。

```powershell
./tools/Compare-AiosDecode.ps1 -Model $model -Reference $reference -Control $control -Candidate $candidate -OutDir $newDir
```

4. 分开测短请求、长请求、混合流量、单路和并发，按相同负载交替多轮。检查长请求是否阻塞短请求、取消是否及时、缓存是否跨工作区污染。记录可实际测得的首字延迟、总耗时、每路与总 token/s、CPU、显存与内存峰值，注明预热、样本量和频率波动。缺少测量的数据不填估值。

交付基线和候选版的绝对值、变化幅度、质量差异与未达目标。影响来宾时在 [VMware](../aios-vmware/SKILL.md) 验证实际路径，里程碑执行 [全量回归](../aios-regression/SKILL.md)。宿主机结果不能直接标作来宾提速。
