# 0098 mix 可恢复版本

标签 `lab-0098-mix-20261222`。构建对应 [工作区验证](../verified.json)与[最近自测](../selftest/README.md)。本次不修改推理算法，保留实测文件，验证干净检出后的恢复。

## 在 Windows 上还原

从有完整本地历史的仓库根执行。新建独立工作目录，保留原来的未提交工作。程序读取的共享 CPU 模块来自冻结的 dc99050，恢复时需有该 Git 对象。只需要 Git、Node.js 和 Windows 的 tar.exe，还原已测版本不需要重新编译。

```powershell
git worktree add --detach ../aios-0098 lab-0098-mix-20261222
Set-Location -LiteralPath ../aios-0098
node tools/restore-0098.cjs
node tools/qwen4-history.cjs 0098 --workspace --check
```

[还原命令](../../../../../tools/restore-0098.cjs)会核对归档与源码，按已记录的字节恢复 EXE、DLL 和 5 个着色器头文件。不同内容的文件不覆盖。当前标签保存的是 2026-12-22 实际自测通过的 Windows x64 本机原生指令构建，历史首轮 EXE、DLL 只有摘要。归档 [0098-win-x64.tar.gz](0098-win-x64.tar.gz) 的 SHA-256 为 `30f7b808d3dc29a067c9655a588f128fe541419dbcb820e0e961b3cf10b9e2ab`。

模型、分词器与生成权重不放进 Git。要在新工作目录推理，需能从相同相对路径读取 models/qwen4-parts、output/qwen4-q8-v1 和 output/qwen4-mtp-q8-v1。也可以从原工作区调用新目录的 EXE 使用原有数据。当前工作区有这些文件，无需重建。使用 RTX 5070 Laptop 8 GB、32 GB 内存，原组合需要每层 104 个 CPU 缓存槽和 42 个 GPU 热专家。

```powershell
node tools/qwen4-history.cjs 0098 --workspace --wave=1 --trace
node tools/qwen4-history.cjs 0098 --workspace --wave=8 --replay
```

## 验证和清理范围

- 在 output/verify-0098-rc 下从暂存内容干净检出，执行 node tools/restore-0098.cjs。恢复 7 项，核对 36 项恢复清单、26 项本地模块、36 项共享模块、5 个着色器与两份二进制。帮助入口正常，按自测原始日志重新统计的四档结果一致。
- 在主工作区执行 `node docs/benchmark/records/lab-restore-0098-active/release/smoke.cjs output/verify-0098-rc`。程序取自恢复目录，模型和题库取自原工作区。[原始日志](smoke.txt)与 0098 的 guard1_3 四题逐词元一致，状态双缓冲和共享专家复核通过。记录复核用 `node docs/benchmark/records/lab-restore-0098-active/release/smoke.cjs --check`。未重新测吞吐。
- 标签取代 output 里的独立 Lab 临时构建、备份和恢复副本，清理清单共 50 个目录及 0097、0101 两份单独的旧源码压缩包。覆盖 35-lab 系列旧产物、0095 草稿、旧版本回退目录、旧 0101 和 0103 实验副本。历史日志、路由与代码差异供复盘，过去依赖旧程序副本的命令仅作历史记录。保留当前 output/aios-lab 和 output/35-lab-src、冻结 CPU 标签、dev 分支、CUDA 及 CUDA 混合版和实机模型。
