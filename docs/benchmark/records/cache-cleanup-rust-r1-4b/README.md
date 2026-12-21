# D 盘第二轮清理与恢复

2026-12-20，按用户确认的前三项清理。处理文件合计 12.34 GiB，D 盘可用空间实测 48.12 → 59.55 GiB，净增 11.43 GiB。文件长度合计与卷可用空间净变化是两个口径，差额未归因。

| 对象 | 处理及恢复 |
|---|---|
| Rust 调试缓存 | 清理 38 个 debug 目录内的 14228 个编译中间文件，3840068017 字节。[按目录清单](rust-dirs.csv)。保留程序、锁文件、发布构建和 aios-inference 目录。后续构建会重新生成所需缓存。 |
| R1 测试盘 | R1-CONCURRENT-INFERENCE/dist/ar5-qemu 下移除 1648 个重复的 4 MiB 文件，保留 m15-ipc-release-service.raw。[文件名、长度、时间及摘要](raw.csv)和[压缩副本](fixture.raw.gz)。每个文件删除前独占读取校验 SHA-256。已实测恢复 r1-capacity-green-service.raw，核对与原件一致后移除试还原文件。 |
| 4B GGUF | 两份文件的 [SHA-256](gguf.sha256) 一致。只删除 output/native-win 下 2497281120 字节的副本。Windows-CPU.cmd、Windows-GPU.cmd 和 launch.cmd 从脚本目录定位到 ../../models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf。核对路径和保留文件哈希，未启动模型推理。若将 native-win 独立拷到别处，需按相对路径提供模型，或放回同名 GGUF 并使用本目录三份 .cmd.original.txt 恢复对应脚本。 |

## 按需恢复 R1 测试盘

在仓库根目录运行 [Restore-R1.ps1](Restore-R1.ps1)。不带参数只校验压缩包和清单。带 -Name 时按原名恢复一个独立文件，带 -All 时恢复所有缺失盘，最多需要约 6.44 GiB。已有文件不会被覆盖。保持各测试盘独立，避免写入时相互影响。

```powershell
$script = '.\docs\benchmark\records\cache-cleanup-rust-r1-4b\Restore-R1.ps1'
& $script
& $script -Name 'r1-capacity-green-service.raw'
# & $script -All
```

未清理 Ubuntu、VMware 模型盘、发布压缩包、原始模型和 35B 当前推理权重。
