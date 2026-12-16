# AIOS

**中文** · [English](README.en.md) · [性能报告](BENCHMARK.md) · [推理引擎](aios-inference/README.md) · [应用开发指南](docs/APP-DEVELOPMENT.md)

AIOS 是用 Rust 编写的 x86_64 操作系统原型。它把模型放进本机的操作流程，让你用一句话打开应用、查询目录或发起文件操作，写入前可以先确认。

我们希望同一套推理代码既能在内存有限的虚拟机里离线问答，也能在 Windows 上独立运行。两版 AIOS 都使用 CPU，Windows 端可以选择 CPU 或 NVIDIA GPU。

## 推理性能

**同机单路全程速度**与 llama.cpp 相比，Windows CPU 高 **36.3%**，GPU Tensor 高 **100.4%**。

Qwen3-4B-Instruct-2507 Q4_K_M，单位 tok/s。单路用天空题，16 个输入 token、64 个输出 token。括号内为相对同设备 llama.cpp 的变化。

| 运行环境 | 硬件 | 单路全程 | 单路解码 | 8 路合计 | 128 路合计 |
|---|---|---:|---:|---:|---:|
| AIOS 桌面版 | 8 vCPU · 3 GiB | 16.36 | 17.02 | — | — |
| AIOS 经典版 | 8 vCPU · 3 GiB | 16.93 | 17.55 | — | — |
| Windows CPU | Ryzen 9 8945HX · 12 线程 | 21.49 (+36.3%) | 22.08 (+38.5%) | 103.65 | — |
| llama.cpp · CPU | Ryzen 9 8945HX · 12 线程 | 15.77 | 15.94 | — | — |
| Windows GPU · Packed | RTX 5070 Laptop | 90.17 (+18.9%) | 95.24 (+24.4%) | 280.89 | — |
| Windows GPU · Tensor | RTX 5070 Laptop | 151.97 (+100.4%) | 152.93 (+99.7%) | 645.54 | **2,450.22** |
| llama.cpp · CUDA | RTX 5070 Laptop | 75.85 | 76.58 | — | — |

Windows 逐项串行实测，预热后取三轮中位数。CPU 两边回答有差异，Tensor 和 llama.cpp CUDA 三轮输出逐 token 一致。全程含输入处理，排除 HTTP 传输。

[查看本轮配置、逐轮结果与计时方式](BENCHMARK.md)

## 两种使用方式

**[桌面版](docs/AIOS-Desktop-C-quickstart.md)**　从任务栏打开资源管理器、任务管理器和设置，再创建一个名为“资料”的文件夹。  [查看动图](docs/benchmark/desktop.gif)

![AIOS 桌面版操作演示](docs/benchmark/desktop.gif)

**[经典版](aios-terminal/README.md)**　启动后直接问答。按 Ctrl+Space 切换拼音，Enter 发送，Esc 中断。全量模型已在 3 GiB 内存的虚拟机中运行。  [查看动图](docs/benchmark/classic.gif)

![AIOS 经典版拼音和英文问答](docs/benchmark/classic.gif)

## 做了哪些优化

- **Windows CPU**　复用线程池，按批量分配核心。本轮使用 AVX-512 VNNI、16 行权重重排和推测解码。
- **GPU**　合并 QKV 投影，使用 INT8 Tensor Core 和 CUDA Graphs 减少重复提交。
- **内存**　按页管理 KV 缓存，只在同一工作区内复用匹配的前缀。经典版省去桌面和运行期文件系统。

## 让模型调用你的应用

[应用开发指南](docs/APP-DEVELOPMENT.md)用一个文本倒序工具演示如何声明能力、签名打包、注册工具和校验权限。示例在主机模拟模型调用，接入桌面需要添加授权与路由。

```powershell
cargo run --locked --manifest-path desktop-c/Cargo.toml --example reverse
```

## 在 Windows 上直接问答

安装 Rust，把模型放在 `models/`，从仓库根目录运行。将命令末尾的 `cpu` 换成 `tensor` 可使用 NVIDIA GPU。

```powershell
$env:RUSTFLAGS='-C target-cpu=native'
$env:AIOS_CPU_THREADS='12'
cargo run --release --manifest-path aios-inference/Cargo.toml --features host --example ask -- ./models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf cpu --stats
```

**[Windows CPU 原生终端截图](docs/benchmark/windows-cpu.png)**

![Windows CPU 原生问答](docs/benchmark/windows-cpu.png)

**[Windows GPU 原生终端截图](docs/benchmark/windows-gpu.png)**

![Windows GPU 原生问答](docs/benchmark/windows-gpu.png)

[桌面版启动指南](docs/AIOS-Desktop-C-quickstart.md) · [经典版构建与启动](aios-terminal/README.md) · [系统操作测试](desktop-c/tests/dialog_suite/README.md)
