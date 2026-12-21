# 0060 35B GPU 容量及路由专家卸载

**CUDA 路线中止。** 已编译 [第一版](build1.txt)，未开始运行。用户明确要求绕过 CUDA，保留 [中止时的补丁](cuda-interrupted.patch)，撤出本轮 CUDA 改动。0059 的历史开关保持关闭。后续实验改用 Direct3D 12 和 Shader Model 6.4 的整数点积。

纯 GPU 容量诊断见 [fit.txt](fit.txt)。Q4 主模型和草稿合计 20182534272 字节，Q8 合计 38122564736 字节，均超出显存。该结论只涉及完整权重存入显存，按路由搬运及混合计算仍可测试。

## 2026-12-20 自研 Direct3D 12 路径

基线 9337812，Windows 11，Ryzen 9 8945HX，32 GB，RTX 5070 Laptop，驱动 617.71。使用系统 D3D12、Windows SDK dxc 和 MSVC，未启用 CUDA 或第三方推理引擎。初次设备探针调用系统 Python 别名失败，改用 PowerShell Add-Type 加载 DLL 成功，正式设备信息见 [校验日志](gpu-verify.txt)。[编译](cl.txt) 和 [原生构建](dxbuild1.txt) 成功，程序、模型索引与源码校验值见 [freeze.csv](freeze.csv)。v1-*.txt 是测试时的源码副本。构建方式见 [0061](../0061-dx-tune/README.md)，把目标改成 output/35-dx。

沿用 0059 的全 Q4 Stripe16，8 线程，单路，FP32 KV，分块预填充，自动 MTP，关闭预读和前缀。每档进程独占，环境及参数保留在各份同名 txt 首行。生成器 v3 种子 dx60，冻结后生成 [32 题](../../0060-dx60.tsv)。[短题](short.tsv) 固定每题 16，长题另用 [0050 历史回归](../0050-accept/long.tsv)，67 输入和 256 输出。每档单轮。

| 工作划分 | 短解码 | 短全程 | 短首字中位数 ms | 长解码 | 长全程 | 长含启动秒 |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 26.10 | 11.80 | 789 | 21.50 | 18.44 | 15.65 |
| gpu，路由专家按需上传，GPU 还计算大注意力投影和词表 | 11.02 | 4.69 | 2106 | 9.34 | 7.61 | 39.18 |
| mixed，CPU 接回路由专家 | 24.87 | 10.77 | 888 | 18.77 | 16.10 | 19.40 |
| head，GPU 仅算词表及分组最大值 | 26.65 | 12.03 | 763 | 22.73 | 19.07 | 17.09 |

解码按首字后 token 和耗时分别加总，全程计预填充，二者均不含进程启动。初版 head 意外拆分了 CPU 的融合注意力投影，0061 恢复融合。所有 GPU 档仍由 CPU 计算激活、路由、状态更新和草稿，未测端到端纯 GPU。仅 gpu 档短题就搬运 608073744384 字节路由专家权重，110756 次计算提交。因此后续只分配部分专家给 GPU。显卡采样从 0061 开始。

[校验](verify.json) 额外比对 48291840 个 FP32 值及选词，逐位一致，不纳入性能。正式 [短输出](short.json) 和 [长输出](long.json) 的输入、停止原因、每个 token 都相同，无语义质量或来宾验收。head 成绩为候选，短输出含启动 46.89 秒高于 CPU 45.97 秒。下一步见 0061。

```powershell
$d='docs/benchmark/inference-sets/records/0060-gpu-experts'
node "$d/run.cjs" gpu-verify cpu-probe
node "$d/run.cjs" gpu-long mixed-long head-long cpu-long gpu mixed head cpu
node "$d/compare.cjs" $d cpu-probe gpu-verify
node "$d/compare.cjs" $d cpu-long gpu-long mixed-long head-long
node "$d/compare.cjs" $d cpu gpu mixed head
```

从仓库根目录执行 `nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv`，读取各缓存 complete 标记。中止的 CUDA 初版沿用 0059 的 build_ptx --qwen4-head 及 cargo build，目标目录 output/35-experts。所有 run.cjs 均独占创建文件，复跑请复制到同级新目录。
