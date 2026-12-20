# 自动预读功能回归（2026-12-20，宿主回归通过）

dev e0a45e8，Windows 8945HX 32 GB。基线 0052、0054。上次 guide 构建两次失败 E0603/E0616，示例访问私有 working_set。核查自动、低预算及连续请求，不评测速度。

修复前 cargo build --release --offline --locked --features host --manifest-path aios-inference/Cargo.toml --example guide --target-dir output/auto-resident-check 在 examples/guide/resident.rs:17 因 working_set 私有失败，available 字段也不可见。两次均未运行模型，未保留完整编译输出。此前 --lib 未覆盖示例。修复后把预算判断移到库中，取消脚本强制预读。初版记录在本目录（output/auto-resident-check），补充可注入内存采样的测试后重新构建，最终记录在 final。

从仓库根运行，日志使用独立新目录，复跑前将 smoke.cjs 中的 final 更换为新的目录名。

~~~powershell
$env:RUSTFLAGS='-C target-cpu=native'
cargo build --offline --locked --manifest-path aios-inference/Cargo.toml --features host --example guide --example qwen4 --release --target-dir output/resident-auto
cargo test --offline --locked --manifest-path aios-inference/Cargo.toml --features host --lib --release --target-dir output/resident-auto
node docs/benchmark/records/auto-resident/smoke.cjs
~~~

[构建](build-final.txt) · [程序 SHA256](binaries.txt) · [97 通过、30 忽略](tests.txt) · [输入和比较逻辑](smoke.cjs)

8 线程单路，4B 加 0.6B 草稿、0.6B 独立、35B 全 Q4 联合 MTP 依次执行。每次启动一个进程，连续两问，每题上限 8 token。以下为自动模式启动快照。映射量不含已重排的堆矩阵和按需查表区。

| 模型 | 待预读字节 | 可用物理字节 | 决策 |
|---|---:|---:|---|
| [4B](final/4B-auto.json) | 446691840 | 13063184384 | warm |
| [0.6B](final/0.6B-auto.json) | 127626240 | 17984258048 | warm |
| [35B](final/35B-auto.json) | 18858442752 | 17199341568 | demand |

每个模型分别运行默认 auto、AIOS_CPU_RESERVE_MIB=65536 的低预算模拟和显式 off。三档同模型输出文本一致，低预算全部 demand。默认保留 4096 MiB，启动或恢复额外留 512 MiB，预读每 64 MiB 内检查，恢复后每请求最多 4 MiB。暂停、恢复与读完停止由模拟内存序列单测覆盖。仅采纳为 Windows CPU 常驻入口的预读策略。未做系统耗尽、35B 自动预读成功、持续换页、长输出、逐 token 对照、来宾或吞吐验收。下一步在空闲内存更高时复核 35B 并计入请求前续读时间。
