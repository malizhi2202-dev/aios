# 第 2 层动态读取实验

Windows x64 宿主 CPU，固定 Qwen3-4B-Instruct-2507 Q4_K_M 模型。要求 AVX512 VNNI、VL、BW、DQ、F16C、FMA，Rust、PowerShell 7、Node、离线 Cargo 依赖。所有引擎插桩仅存在于 output 下的副本。层号从零开始。

## 复现

从仓库根执行。先完成 [0009 探测](../ffn-probe/README.md) 与 [0010 排列拟合](../ffn-cluster/README.md)，保留 output/ffn-study/base.log 与 output/ffn-cluster/cluster.bin。每次使用新目录。每个原生命令退出码非零时停止，保留原记录。

```powershell
$ErrorActionPreference='Stop'
$run='ffn-route-repeat'
New-Item -ItemType Directory "output/$run"
node tools/ffn-route/build.cjs $run cal
$env:AIOS_CPU_THREADS='12'
$env:AIOS_CPU_FORECAST='3'
$env:AIOS_CPU_REPACK='1'
$env:AIOS_CPU_AVX2_ONLY='0'
$env:AIOS_CPU_NO_PIN='0'
$env:AIOS_PINNED='1'
Push-Location "output/$run"
./cal.exe ../../models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf cpu ../../docs/benchmark/inference-sets/0009-af03964be37cbc9d.tsv 1 > cal.txt 2>cal.err
Pop-Location
node tools/ffn-route/fit.cjs $run
node tools/ffn-route/build.cjs $run bench
Push-Location "output/$run"
$env:FFN_ROUTE='audit'
./bench.exe ../../models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf cpu ../../docs/benchmark/inference-sets/0009-af03964be37cbc9d.tsv 1 > smoke.txt 2>smoke.err
Pop-Location
./tools/ffn-route/run.ps1 -Run $run -SetPath docs/benchmark/inference-sets/0011-b3e738d0c881ad17.tsv
Push-Location "output/$run"
$set=(Resolve-Path ("../../"+(Get-Content set.txt))).Path
../ffn-study/control.exe ../../models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf cpu $set 1 > control.txt 2>control.err
Pop-Location
node tools/ffn-route/summary.cjs $run
node tools/ffn-route/report.cjs $run
```

若只复测归档的布局，可从 0011-route 归档复制 plan.bin 到新运行目录，跳过 cal 和 fit。独立新测在冻结后省略 -SetPath 生成新题，跑完才执行 `node tools/ffn-route/archive.cjs $run`。首测归档写入新目录，复测保留在 output。-Start 仅用来恢复尚未执行的后续轮次。

## 读取规则

1. fit.cjs 比较 0009 的校准输出与原有完整基线。采用该题集 1–8 个位置的全部前向样本，含预热、重复请求与草稿，统计每行 Up 绝对值均值。继承共同激活排序的前 304 组。在后半部分按 SiLU 绝对值几何均值乘 Up 绝对值均值降序重组。plan.bin 先保存 9,728 个小端 u16 旧行号，再保存按新顺序排列的 f32 均值。
2. 加载时按同一顺序重排第 2 层 Gate 与 Up 的 Q4_K 行。从打包后的 Up 权重算出每个候选后缀的行 L2 范数，外加对缩放和偏置浮点误差的保守余量。每行有 0、2、5、8、9 五个检查点，每点的编号表示已读取的 256 列块数。权重和界表常驻内存。
3. 每次计算全部 Gate 和前半部分 Up，从完整结果得到各位置峰值下界 P。引擎使用整个位置的 9,728 个输出共享量化比例。令阈值为 0.499 × P / 8191。只有一组中所有位置和所有行的 |SiLU(Gate)| × 历史 Up 绝对值均值均小于两倍阈值，才进入分段计算。其余组直接完整计算。
4. 已计算的 Up 前缀取绝对值，加上未读权重行与对应输入后缀的 L2 范数乘积，再乘 |SiLU(Gate)|。如果所有位置的所有行上界都小于阈值，整组在当前量化规则下可置零，而且不影响用于量化的峰值。否则沿原始 Q4 块顺序继续累加到下一检查点，最迟补齐全部 10 块。历史预测只影响检查安排。宽批次超过 8 个位置执行原有完整内核。进入 Down 前恢复原通道顺序。
5. audit 模式另算一次完整 Gate/Up，用原量化函数比较每个位置的全部 9,728 个整数、304 个分组和及缩放系数的位表示。额外核对路径不计入性能结果。该方法依赖当前内核、有限浮点输入和共享峰值量化规则，未提供跨内核的形式化证明。

## 统计

- 每条 ROUTE 记录依次为批号、前向位置数、第 2 层 Gate/Up 总纳秒、后半段直接完整组数、进入检查后补齐组数、在五个检查点停止的组数、少访问的打包权重字节、审计位置数。OTHER 统计其他层 Gate/Up、全部 Down、注意力投影和输出头派发的矩阵字节。每个打包块计 2,368 字节。宽批次和原版的后半段全部归入直接完整组。
- 每次前向每个逻辑块或表项计一次。索引按 x64 usize 计，预测值和每轮读到的范数按 f32 计。未测缓存、实际 DRAM 数据、临时激活、线程同步流量及重复读取。动态路径的前向计时包含分组调度、检查、补算及恢复通道顺序。
- 批号 0 预热，1–10 正式，11 独立重复。每轮按 [workload 约定](../../docs/benchmark/inference-sets/README.md) 统计，版本汇总取四轮中位数。进程峰值包含启动和预热，私有内存每 50 ms 采样。宽度 1/2/4/8 表示请求数，前向位置数还受到推测解码与输入分块影响。
