# AIOS

[中文](README.md) · **English** · [Benchmarks](BENCHMARK.en.md) · [Inference engine](aios-inference/README.md) · [App development](docs/APP-DEVELOPMENT.en.md)

AIOS is an x86_64 operating system prototype written in Rust. Ask the desktop to open an app, show your current directory or prepare a file operation. You can review changes before writing to disk.

We built the engine to answer questions offline in a small virtual machine and to run independently on Windows. Both AIOS editions use the CPU. On Windows you can choose a CPU or an NVIDIA GPU.

## Inference performance

**Single-request throughput on the same machine** exceeded llama.cpp by **36.3%** on Windows CPU and **100.4%** on GPU Tensor.

Qwen3-4B-Instruct-2507 Q4_K_M, in tok/s. One sky question with 16 input and 64 output tokens. Percentages compare each Windows backend with llama.cpp on the same device.

| Environment | Hardware | Single overall | Single decode | 8 total | 128 total |
|---|---|---:|---:|---:|---:|
| AIOS Desktop | 8 vCPU · 3 GiB | 16.36 | 17.02 | — | — |
| AIOS Classic | 8 vCPU · 3 GiB | 16.93 | 17.55 | — | — |
| Windows CPU | Ryzen 9 8945HX · 12 threads | 21.49 (+36.3%) | 22.08 (+38.5%) | 103.65 | — |
| llama.cpp · CPU | Ryzen 9 8945HX · 12 threads | 15.77 | 15.94 | — | — |
| Windows GPU · Packed | RTX 5070 Laptop | 90.17 (+18.9%) | 95.24 (+24.4%) | 280.89 | — |
| Windows GPU · Tensor | RTX 5070 Laptop | 151.97 (+100.4%) | 152.93 (+99.7%) | 645.54 | **2,450.22** |
| llama.cpp · CUDA | RTX 5070 Laptop | 75.85 | 76.58 | — | — |

Each Windows backend ran separately. Values are medians of three warm trials. CPU answers differed. Tensor and llama.cpp CUDA matched token for token in all three sky trials. Overall rates include prefill and exclude HTTP transport.

[See settings, individual runs and timing](BENCHMARK.en.md)

## Two ways to use AIOS

**[Desktop](docs/AIOS-Desktop-C-quickstart.md)**　Open the file manager, task manager and settings from the taskbar, then create a folder named “资料”.  [Open GIF](docs/benchmark/desktop.gif)

![AIOS Desktop operating system demo](docs/benchmark/desktop.gif)

**[Classic](aios-terminal/README.md)**　Boot straight into a prompt. Ctrl+Space toggles Pinyin, Enter sends a question and Esc interrupts generation. The full model ran in a 3 GiB VM.  [Open GIF](docs/benchmark/classic.gif)

![AIOS Classic answering questions in Chinese and English](docs/benchmark/classic.gif)

## Optimizations

- **Windows CPU**　Persistent workers adapt to batch size. This run used AVX-512 VNNI, 16-row weight repacking and speculative decoding.
- **GPU**　Fused QKV projections, INT8 Tensor Cores and CUDA Graphs reduce repeated launches.
- **Memory**　Paged KV storage reuses matching prefixes within one workspace. Classic omits the desktop and runtime filesystem.

## Expose an app to the model

The [app development guide](docs/APP-DEVELOPMENT.en.md) walks through a text reversal tool, from its manifest and signed package to registration and permission checks. The host example simulates a model call. Desktop integration requires an explicit grant and route.

```powershell
cargo run --locked --manifest-path desktop-c/Cargo.toml --example reverse
```

## Run the engine on Windows

Install Rust, put the model in `models/` and run from the repository root. Replace `cpu` with `tensor` for an NVIDIA GPU.

```powershell
$env:RUSTFLAGS='-C target-cpu=native'
$env:AIOS_CPU_THREADS='12'
cargo run --release --manifest-path aios-inference/Cargo.toml --features host --example ask -- ./models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf cpu --stats
```

**[Windows CPU console screenshot](docs/benchmark/windows-cpu.png)**

![Windows CPU console](docs/benchmark/windows-cpu.png)

**[Windows GPU console screenshot](docs/benchmark/windows-gpu.png)**

![Windows GPU console](docs/benchmark/windows-gpu.png)

[Desktop setup](docs/AIOS-Desktop-C-quickstart.md) · [Build and boot Classic](aios-terminal/README.md) · [System tests](desktop-c/tests/dialog_suite/README.md)
