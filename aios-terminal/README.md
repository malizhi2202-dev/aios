# AIOS 经典版 · AIOS Classic（AIOS Terminal）

独立的 x86_64 UEFI 终端程序。一个会话、一个模型、CPU 推理。没有桌面、应用服务、运行期文件系统或网络。UEFI 从引导分区读取程序，模型通过独立的只读用途磁盘装载。

## 在本机直接运行

在 VMware Workstation 打开 `dist/AIOS-Terminal.vmx`，点击启动。所在目录已经包含引导程序、虚拟磁盘和模型副本。默认 12 vCPU、3 GiB，建议让其他推理进程与虚拟机保持关闭。不要双击 EFI 文件当作 Windows 应用运行。

- 点击终端使键盘焦点进入虚拟机。英文可输入 `Why is the sky blue?`，回车提交。
- Ctrl+Space 开关拼音。输入 `nihao`，空格确认“你好”，回车提交。
- 退格删除一个字符。Esc 清空输入或中断推理。每轮自动清理上次的推理状态。
- 输入最多 128 个 UTF-8 字节。交互版最多生成 96 token，整段生成后绘制结果。点击 VMware 的关机按钮可结束运行。等待输入时仍会轮询，运行结束后建议关闭它。

## 重新构建

仓库通过相对路径复用硬件、字体、输入和推理代码。单独复制 `dist/` 即可在兼容的 VMware 主机上运行，开发时保留整个源代码仓库。Git 忽略构建目录和权重。构建需要 64 位 PowerShell 7、Rust UEFI 目标、缓存的依赖及 AVX2/FMA 虚拟处理器。

从仓库根目录执行。若已经有合格的模型盘，可跳过第一行并修改 `$disk`。始终使用新的输出目录。

```powershell
./desktop-c/scripts/build-qwen-disk.ps1 -Destination ./aios-terminal/dist/model
$disk='./aios-terminal/dist/model/model.vmdk'
./aios-terminal/scripts/build-terminal.ps1 -ModelDisk $disk -OutDir ./aios-terminal/dist/live
./aios-terminal/scripts/build-terminal.ps1 -ModelDisk $disk -OutDir ./aios-terminal/dist/bench -Benchmark
```

新目录里的 `AIOS-Terminal.vmx` 分别对应普通版与自动测试版。测试版串口文件 `guest.log` 包含模型校验、两道题、时间戳、逐 token 编号、屏幕像素与键盘扫描码测试。用户版不记录问答。不要在同一时间启动共享同一个模型盘的两个实例。

[中英文性能报告](../README.md) · [数据核验](../docs/benchmark/verify.cjs) · [独立包清单](Cargo.toml) · [程序入口](src/main.rs)
