# 0063 独立引擎与全 Q8 预读

冻结原纯 CPU 标签 dc99050，从其 Git 对象读取所需模块。0062 迁移前的增量和文件摘要见 pre-isolation.patch.txt、migration.json。新程序从编译期排除旧 GPU 模块。对全 Q8 验证注意力前预测专家、增加缓存槽及向量选词，原版源码不动。

## 迁移与复现

上一轮未提交的 7 个已跟踪文件增量见 [pre-isolation.patch.txt](pre-isolation.patch.txt)。新增 top.rs 与 dx12 目录随实验迁移，迁移前逐个核对 SHA-256，见 [migration.json](migration.json)。原目录按当前仓库提交 9337812 还原，并用 `git diff --exit-code HEAD -- aios-inference` 核对。原始纯 CPU 对照仍为标签 cpu-resident-20261220。新程序在独立目录实现，无需旧引擎编译产物。详情见[构建说明](../../../../../aios-inference-lab/README.md)。

- [首次编译检查](check1.txt) 发现 host 特性声明缺失，补齐声明。[首次构建](build1.txt) 的 SHA-256 为 C60F2BB95761D7730FA3DE14C0449F0BB3CC7F977105125F899620C12CF42409。加入预读后的[构建](build2.txt)与[冻结摘要](freeze.csv)对应本轮全部测试。
- [依赖树](tree.txt)中 sha2 仅用于摘要，未引入第三方推理或矩阵计算库。[程序导入](dependents.txt)只有 Windows 和运行库。[动态加载点](loaders.txt)仅指向同目录自研 aios_dx12.dll，本轮未启用、CPU 输出目录不带此 DLL。
- 控制为独立程序关闭预读、向量选词与映射。迁移前后以 0062 的 4 题逐 token 复核，[结果一致](compat.json)。首次跨目录核对时检查脚本把目录也算入标签，发生断言，已改为文件名比较并用原日志复算。未把迁移前的程序成绩混进新 A/B。

## 全 Q8 单路

Ryzen 9 8945HX，32 GiB DDR5-5200，Qwen4-35B-A3B，VNNI Q16、8 线程、每层 88 槽，FP32 KV，自动 MTP，公共前缀 16，显式禁止混合和 GPU。用 `node tools/New-InferenceSet.cjs lab63` 生成[独立题集](../../0063-lab63.tsv)。[实际输入](short.tsv)每题生成上限 16。每个标签的新进程串行运行，系统缓存未清空。每次记录真实请求、逐 token ID、停止原因、波次间隔、耗时、内存、缺页、配置和退出码。

```powershell
$d='docs/benchmark/inference-sets/records/0063-lab-q8'
$env:RUSTFLAGS='-C target-cpu=native'
node aios-inference-lab/prepare.cjs
cargo build --manifest-path aios-inference-lab/Cargo.toml --target-dir output/35-lab --offline --locked --release
node "$d/run.cjs" q8-b-review q8-b-quick q8-p-quick q8-pp-quick q8-s-quick q8-v-quick
node "$d/run.cjs" q8-b-short-a q8-p-short-a q8-p-short-b q8-b-short-b
node "$d/check.cjs" q8-b-short-a q8-p-short-a q8-p-short-b q8-b-short-b
```

原日志用独占创建保护，复跑使用新的尾缀。后续 0064 加入可选全 Q8 GPU 后需重记程序散列。[四题诊断](quick.json)以 b 为基线 10.88，p 提前读 1 个专家 11.41，pp 读 2 个 10.96，s 扩至 96 槽 10.93，v 向量选词 11.00。96 槽把工作集峰值从 14.29 增至 15.29 GiB。以上均未默认打开。

| [32 题原始对照](short.json) | 生成 token/s | 含输入 token/s | 首字中位 s | 波次间隔 P95 ms | 主模型等待 s |
|---|---:|---:|---:|---:|---:|
| [对照 A](q8-b-short-a.txt) | 11.12 | 5.48 | 1.491 | 260.29 | 25.55 |
| [预读 A](q8-p-short-a.txt) | 11.29 | 5.43 | 1.519 | 251.35 | 23.96 |
| [预读 B](q8-p-short-b.txt) | 11.56 | 5.63 | 1.452 | 251.13 | 23.20 |
| [对照 B](q8-b-short-b.txt) | 11.34 | 5.57 | 1.458 | 251.34 | 25.65 |

两轮合并以总生成数除以总解码时间，首 token 单列。预读前后 11.231 → 11.424（+1.72%），含输入不含进程启动 5.524 → 5.528。预读命中 7508/11800，读等待 51.19 → 47.15 s。计入未命中猜测，物理读请求可能增多，未测磁盘总字节。正式路由全量重算，各轮所有输入、输出 token 和停止原因相同。保留实验开关，不推广。未达到单路 15，未验收来宾、长上下文、并发和跨引擎排名。

[逐题和分组复核](paired.json)按题号、场景和长短统计。64 个配对中 44 个解码时间缩短。短提示组的合并解码反而从 12.54 降到 12.37，首字均值 1.26 → 1.38 秒。总体均值不能代表所有题型。

当前实验源码已加入 0064 的 GPU Q8 实现。为复现 0063 保留[从 0064 回到 0063 的源码差异](lab63-from-64.patch)，仅对独立引擎的副本使用。已执行 git apply --check 检查可应用性，未改动正在使用的版本。
