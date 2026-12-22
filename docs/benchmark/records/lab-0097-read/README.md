# 0097 冷读取的独立实验

2026-12-22，d55cf4a 加 [0097 工作区](../lab-q8-restore-0097-0098/solo97/README.md)。基线 18.92/23.05/26.78/27.88，八路最高 28.98。[上轮](../lab-q8-restore-0097-0098/integrity97/README.md)同容量普通冷专家读均值单路 2.16→2.63 ms、四路 2.80→4.20 ms。此轮先单独测 Windows 文件读取的分段深度，验证同一专家的 gate/up 和 down 内容。仅测试真实文件读取，不使用模型输出或新题排名。另测原始 PLE 的 256 字节访问。所有实验在独立目录，不修改权重或归档。运行 rustc --edition=2024 -O 编译下列独立探针。

## 20261222-97READ 直接读取

[探针](bench.rs)对每个专家以独立线程读取 gate/up 和 down 两部分，基准为原有同步读。使用 [Windows 原生重叠 I/O](split.rs)，gate/up 拆 N 段，down 拆 max(1,N/2) 段，按 4 KiB 对齐。每个并行度和每档分段在计时前逐字节对照一次，覆盖两种文件。随后每档固定 96 组位置，按 1、2、4、8、16 段递增再反序各一次。[完整日志](bench.txt)包含分位数。下表是两次均值的平均，单位为从提交一组任务到全部返回的毫秒数。组数是并行读取的专家数，与推理请求并发数无直接对应关系。

| 专家数 | 原同步 | 2 段 | 4 段 | 8 段 | 16 段 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.268 | 1.170 | 1.776 | 2.329 | 3.367 |
| 2 | 1.993 | 2.533 | 3.429 | 4.467 | 6.096 |
| 4 | 3.970 | 4.938 | 6.355 | 8.335 | 10.896 |

单专家首次 1.513→1.065 ms，反序 1.024→1.274 ms，方向相反。2/4 组拆两段分别多耗约 27%/24%，两个次序均回退。未把分段代码带入推理程序，自动与手动均无入口。第二轮末档已用原同步读取复跑。仅在存储设备或 I/O 调度方式变化后重新评估。

```powershell
$m='docs/benchmark/records/lab-0097-read'
$t='output/aios-lab-0103'
New-Item -ItemType Directory -Force -Path $t
rustc --edition=2024 -O $m/bench.rs -o $t/bench.exe
& "$t/bench.exe"
```

## 20261222-97PLE 原始查表

直接在 [0103 推理对照](../../inference-sets/records/0103-q8-read/README.md)内测量 16 行读取，不另用模拟索引。对照为逐行 read_at，候选为 [线程池并行读](ple_read.rs)。同一程序使用 AIOS_LAB_Q8_PLE_PARALLEL=0/1，未修改原始数据、专家文件读取或缓存分配。采样 lookup_ns 包含等待与汇总，access_ns 会叠加并行时间，不用于计算节省量。

[首次构建](build.txt)的清单相对路径错误，未开始编译。修正 [脚本](build.cjs)后核对 0097 源码摘要再生成隔离副本，[第二次构建](build2.txt)通过。运行 node docs/benchmark/records/lab-0097-read/build.cjs 需要已恢复的 output/aios-lab-recovered/0097。
