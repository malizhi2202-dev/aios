---
name: aios-inference
description: 对 AIOS 的 Qwen 推理、KV 缓存、量化、并发调度、CPU 或 GPU 优化做同条件对照，核查速度、正确性及来宾适用性。
---

# AIOS 推理性能验证

先确认要改善的路径和指标。阅读 [推理引擎说明](../../../aios-inference/README.md) 和 [长短请求互扰验收](../../../AIOS-TESTING.md)。宿主机并发服务、单请求控制台、虚拟机工作台使用的路径可能不同。查清调用链和功能开关再选择基线。

## 同条件比较

1. 固定模型与分词器、参考输入与顺序、上下文、采样与输出上限、并发度、缓存冷热、硬件和构建参数。记录源码差异、二进制与模型摘要。一次聚焦一个可解释的变更。
2. 在 `aios-inference/` 按需运行 `cargo test --offline --no-default-features` 和 `cargo test --offline --all-targets --features host`。对计算等价的改动比较逐请求 token、停止原因和输出长度。近似计算或量化改动保留具体差异并评估回答质量，不用平均吞吐掩盖错误。
3. 适用 NVIDIA 宿主机和兼容的 scale 二进制时，可从仓库根目录用 [对比脚本](../../../tools/Compare-AiosDecode.ps1)。先核对 nvidia-smi、参考集长度和下列参数。指定全新的输出目录，不让两份二进制争用设备。

```powershell
./tools/Compare-AiosDecode.ps1 -Model $model -Reference $reference -Control $control -Candidate $candidate -OutDir $newDir
```

4. 分开测短请求、长请求、混合流量、单路和并发，按相同负载交替多轮。检查长请求是否阻塞短请求、取消是否及时、缓存是否跨工作区污染。记录可实际测得的首字延迟、总耗时、每路与总 token/s、CPU、显存与内存峰值，注明预热、样本量和频率波动。缺少测量的数据不填估值。

交付基线和候选版的绝对值、变化幅度、质量差异与未达目标。影响来宾时在 [VMware](../aios-vmware/SKILL.md) 验证实际路径，里程碑执行 [全量回归](../aios-regression/SKILL.md)。宿主机结果不能直接标作来宾提速。
