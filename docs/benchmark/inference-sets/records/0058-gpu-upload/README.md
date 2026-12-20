# 0058 GPU Tensor 上传缓冲（回退）

dev dc99050，Windows RTX 5070 Laptop 8 GB，4B Q4_K_M，保持 CUDA Graph 与数值内核。对比原固定栈数组和按批宽复用缓冲，验证逐 token 与全程吞吐。两版 workload 采用 release host target-cpu=native，使用 Measure-InferenceSet.ps1。

## 假设与范围

Resident::compute 对每次上传分配并清零最大宽度的消息数组。候选使用每个 Resident 独立的可复用缓冲，只清零当前批宽的页表区域，其他上传区域由旋转系数、选中位置和输入 token 覆盖。上传字节数和 GPU 计算不变。[补丁](upload.patch)仅针对本轮，基线为 cpu-resident-20261220。显卡为 RTX 5070 Laptop 8151 MiB，驱动 617.71。模型 Qwen3-4B-Instruct-2507 Q4_K_M。运行中的 mode=tensor、gpu_bytes、cpu_rows、graph_launches 见日志，未测 CPU 回退和 Packed。

## 复现

使用两个独立源目录（基线与基线应用补丁），分别在根目录构建。将生成的 workload.exe 分别保存为 output/0058-baseline.exe 和 output/0058-candidate.exe。生成题集的命令为 node tools/New-InferenceSet.cjs gpu58。首次生成后只复用[原始题集](../../0058-gpu58.tsv)。记录哈希、开关、首测和反序原始结果分别见 [ABBA](ABBA.txt) 和 [BAAB](BAAB.txt)。复测另选新日志文件。

~~~powershell
$env:RUSTFLAGS='-C target-cpu=native'
cargo build --manifest-path aios-inference/Cargo.toml --offline --locked --release --features host --example workload --target-dir output/resident-auto
$env:AIOS_DISABLE_GRAPHS=$null
$env:AIOS_PINNED='1'
$env:AIOS_CPU_THREADS='12'
$env:AIOS_CPU_FORECAST='3'
$env:AIOS_CPU_REPACK='1'
$env:AIOS_CPU_NO_PIN='0'
$env:AIOS_CPU_AVX2_ONLY='0'
foreach ($order in 'ABBA','BAAB') {
    ./tools/Measure-InferenceSet.ps1 -Control output/0058-baseline.exe -Candidate output/0058-candidate.exe -Mode tensor -Model models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf -Rounds 3 -Order $order -OutFile "output/0058-$order.txt" -SetPath docs/benchmark/inference-sets/0058-gpu58.tsv
}
node tools/Summarize-InferenceSet.cjs output/0058-ABBA.txt output/0058-BAAB.txt
~~~

32 道混合长短题，按题集工作区、顺序和 16–64 token 预算执行。每轮先用独立工作区预热 8 请求，再依次测单路、2/4/8 路和一次重复请求。混合统计排除预热和重复题。全程吞吐按输出 token 总量除以各批次时长之和，按轮取中位数。首字按轮内中位数再取轮间中位数，间隔 P95 同样逐轮再取中位。未测长上下文或独立评判回答质量。

## 结果与决定

两种顺序各跑 4 个进程，每个进程 3 轮。全部 24 轮共 792 条输出的题号、输入长度、停止原因和逐 token ID 与参考轮一致（含每轮 1 个重复请求）。[汇总](combined.json)按基线 A 与候选 B 各 12 轮计算。

| 负载 | A 全程 t/s | B 全程 t/s | 变化 | A → B 首字 ms | A → B 间隔 P95 ms |
|---|---:|---:|---:|---:|---:|
| all | 335.341 | 335.722 | 0.11% | 33.578 → 33.599 | 9.21 → 9.197 |
| solo | 154.611 | 154.81 | 0.13% | 11.177 → 11.191 | 9.146 → 9.081 |
| pair | 219.678 | 219.244 | -0.20% | 13.823 → 13.819 | 9.069 → 9.081 |
| four | 311.043 | 311.36 | 0.10% | 23.236 → 23.298 | 9.127 → 9.113 |
| eight | 546.937 | 547.607 | 0.12% | 38.791 → 38.153 | 9.244 → 9.241 |
| replay | 124.498 | 124.637 | 0.11% | 12.783 → 12.602 | 9.089 → 9.088 |

ABBA 混合 −0.06%，BAAB +0.23%，合并 +0.11%，2 路两种顺序均下降。未证明稳定收益，移除候选变更，保留补丁和日志。下轮先测设备端各阶段占比，再决定是否优化投影或注意力。未测高于 8 路的服务流量。
