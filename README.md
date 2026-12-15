# AIOS

AIOS 是一个以任务为中心的独立操作系统原型，使用 Rust 开发，当前面向 x86_64 UEFI 虚拟机。桌面工作台将本地模型推理、工具调用和用户审批串联起来。

## 代码导航

- [desktop-c](desktop-c/) 包含内核、UEFI 启动、用户态工作台和测试。
- [aios-inference](aios-inference/README.md) 包含推理引擎和宿主机验证说明。
- [desktop-c/scripts](desktop-c/scripts/) 包含来宾系统和 VMware 启动盘构建脚本。
- [测试记录](AIOS-TESTING.md) 和 [路线图](ROADMAP.md) 记录各阶段的目标和验证方法。

## 运行 Agent 测试

安装 Rust 1.85 或更高版本后，在仓库根目录执行以下命令。

```sh
cargo test --manifest-path desktop-c/Cargo.toml --test agent_harness
```

仓库不包含本地工具链、GGUF 模型、虚拟机磁盘或历史构建快照。测试目录中的签名密钥仅供测试使用。
