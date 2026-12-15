# AIOS and Windows inference benchmarks

[中文](BENCHMARK.md) · **English**　|　[Trial viewer](docs/benchmark/viewer.html) · [Local comparison](docs/benchmark/compare.html) · [Windows records](docs/benchmark/results.json)

**AIOS has two operating system editions.** [Desktop](docs/AIOS-Desktop-C-quickstart.md) provides a graphical workbench, local tools and approval prompts. [Classic](aios-terminal/README.md) is the standalone AIOS Terminal program, with a text prompt and CPU inference.

**The [inference engine](aios-inference/README.md) also runs independently.** Both AIOS editions use guest CPUs. Native Windows programs run on the host CPU or NVIDIA GPU without booting AIOS. All four paths share the [Qwen compute core](aios-inference/src/core.rs), with different scheduling, memory and display costs.

## Four measured environments

Windows ran on December 16, 2026. AIOS ran on December 15. Single request, Qwen3-4B-Instruct-2507 Q4_K_M, output tok/s. Overall rates include prefill. Decode starts after the first token.

| Environment | Execution path | Sky overall | Sky decode | Abstract overall | Tested concurrency |
|---|---|---:|---:|---:|---:|
| AIOS Desktop | CPU · 8 vCPUs, 3 GiB, live redraw | **16.36** | 17.02 | 14.49 | 1 |
| AIOS Classic | CPU · 8 vCPUs, 3 GiB, terminal | **16.93** | 17.55 | 14.94 | 1 |
| Native Windows CPU | Ryzen 9 8945HX · 12 projection threads | **21.49** | 22.08 | 18.54 | 8 |
| Native Windows GPU | RTX 5070 Laptop · CUDA Tensor | **151.97** | 152.93 | 143.46 | 128 |

Windows CPU delivered **103.65 tok/s** across eight simultaneous requests. Windows GPU delivered **2,450.22 tok/s** across 128. Both figures are batch totals. We tested a single stream in each AIOS edition. Packed and Tensor below are two Windows GPU implementations.

![Single-request throughput and first-token latency across AIOS and Windows backends](docs/benchmark/single.svg)

## Precision before performance

**All four local environments share one GGUF. The two AIOS editions and Windows CPU align on the main projection and cache precision.** Their schedulers differ.

[Reading the GGUF tensor directory](docs/benchmark/weights.cjs) yields 398 tensors, including 216 Q4_K, 37 Q6_K and 145 FP32. These are tensor counts, not parameter shares. Q4_K_M describes a mixture of weight formats. Activations, accumulators and KV storage also matter.

| Path | Projection inputs and arithmetic | KV storage | Scope |
|---|---|---|---|
| AIOS Desktop and Classic | [INT16 activation storage](aios-inference/src/kernel.rs), approximately ±8191, INT32 block sums and FP32 rescaling | [FP16](aios-inference/src/core.rs) | Both eight-vCPU editions use the same CPU precision |
| Windows CPU | Same activation quantization and numerical formats, [threaded projections](aios-inference/src/host/cpu.rs) | FP16 | Matches guest formats across different environments |
| Windows GPU · Packed | Grouped INT8 activations, DP4A integer dot products | [Default FP32](aios-inference/src/precision.rs) | Same GGUF as Tensor, different kernels |
| Windows GPU · Tensor | [Main projections use INT8 × INT8 with INT32 accumulation](aios-inference/src/host/resident.cu) and floating-point rescaling | Default FP32 | Activation and cache precision differ from CPU |

**Matching weights do not guarantee identical answers.** Across three sky runs, Windows CPU and Tensor matched exactly in **0/3** cases. Packed and Tensor matched in **3/3**. At eight requests Packed and Tensor matched in **18/24**. Token agreement measures consistency alone.

The GIFs use frames from isolated VMware test guests with shortened pauses. Desktop replays system actions and a Ctrl+A confirmation. Classic uses simulated keyboard scan codes for Pinyin and English.

## AIOS Desktop and Classic on eight vCPUs

We alternated isolated VMware guests. Round A ran [Desktop](docs/benchmark/records/cpu8-a-desk.txt) before [Classic](docs/benchmark/records/cpu8-a-term.txt). Round B ran [Classic](docs/benchmark/records/cpu8-b-term.txt) before [Desktop](docs/benchmark/records/cpu8-b-desk.txt). Each boot included one warm-up and three measured trials per prompt. The table uses six-trial medians per edition and question. All 24 answers matched the Windows CPU token IDs. The viewer reconstructs the text from those matches.

| Sky prompt | A overall | B overall | Median TTFT | Dispatches using all 8 vCPUs | Mean callback time share |
|---|---:|---:|---:|---:|---:|
| Desktop | 15.75 | 16.52 | 207.05 ms | 9,237 / 11,217 | 84.92% |
| Classic | 16.94 | 16.93 | 188.68 ms | 9,237 / 11,217 | 87.33% |

Classic was about **3.5% faster** on the sky prompt. Both guests cleared state and received the original prompt directly. Desktop kept live drawing, cancellation and user-mode dispatch, bypassing intent routing and rewriting. Classic drew after generation. Callbacks include memory waits and host scheduling delays, so these percentages cannot establish physical CPU utilization. [Cycle conversion](docs/benchmark/cpu8.cjs) uses VMware’s logged frequency of about 2,495 MHz. The Desktop UI timer returned 3,000 MHz in this test, which would overstate rates by roughly 20.2%. We corrected the report and left the installed program unchanged.

## Native Windows console and AIOS Classic captures

These December 16 captures show [ask.exe](aios-inference/examples/ask.rs) running in a Windows console. The CPU process exited before the GPU process started. Each read the [sky question and short abstract task](docs/benchmark/records/windows-questions.txt) in order. The first prompt had no warm-up. Rates include streamed console output. The table uses the median of three warmed benchmark trials.

### Windows CPU · 12 threads

![Native Windows CPU console](docs/benchmark/windows-cpu.png)

[Console text](docs/benchmark/records/windows-cpu.txt) shows zero GPU projection rows on both answers.

### Windows GPU · CUDA Tensor

![Native Windows GPU console](docs/benchmark/windows-gpu.png)

[Console text](docs/benchmark/records/windows-gpu.txt) shows zero CPU projection rows on both answers. Both backends reached the 64-token cap on the sky prompt and finished the abstract after 25 tokens.

### AIOS Classic · 12 vCPUs

The [sky](docs/benchmark/aios-sky.png) and [abstract](docs/benchmark/aios-paper.png) captures come from the [guest display buffer](docs/benchmark/records/termcn.txt) in trial 3 of the CPU sweep. The [trial viewer](docs/benchmark/viewer.html) shows the responses by trial. These captures and GIFs used automated inputs. Physical typing, voice and host clipboard transfer were outside this test.

## Conditions for Windows and the Classic CPU sweep

- **Hardware.** Ryzen 9 8945HX, 16 cores and 32 threads, 32 GiB RAM. RTX 5070 Laptop GPU, driver 617.71, 8,151 MiB visible. Windows ran CPU, Tensor, Packed, wide Tensor, llama.cpp CPU and llama.cpp CUDA sequentially.
- **Model.** Qwen3-4B-Instruct-2507 Q4_K_M, 2,497,281,120 bytes. SHA-256 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`. Backends can use different internal precision and reduction order with the same GGUF.
- **Timing.** One warm-up, three measured rounds after model load. Greedy generation, up to 64 tokens per request with early termination. Each trial resets request state. Total throughput divides generated tokens by batch wall time, including prefill and excluding model load, final rendering and screenshots. TTFT measures the first token callback. Decode rate is `(N−1)/(last token time−first token time)`. Matched guests use the VMware clock rate. The separate CPU sweep uses a firmware-calibrated TSC. Each column has its own median.
- **Samples.** The single-request cases were timed separately. Widths 2, 4 and 8 used the first N of [eight prompts](aios-inference/examples/questions.inc), with yellow leaves as the second question. Widths 16–128 used the [wide workload](aios-inference/examples/scale.rs). Prompt mix varies by width. These short bursts had no fixed clock or power limit and no sustained arrival stream.

## Windows single-request results against llama.cpp

Same machine, model and sky prompt. Each run used greedy decoding with 16 input and 64 output tokens. Both CPU engines used 12 configured threads and FP16 KV. GPU engines used FP32 KV.

| Backend | Overall 1 | Overall 2 | Overall 3 | Median overall tok/s | Median decode tok/s |
|---|---:|---:|---:|---:|---:|
| Windows CPU | 21.49 | 21.63 | 21.38 | **21.49** | 22.08 |
| llama.cpp CPU | 15.98 | 15.77 | 15.18 | **15.77** | 15.94 |
| Windows Packed | 87.06 | 90.17 | 90.50 | **90.17** | 95.24 |
| Windows Tensor | 163.94 | 151.97 | 143.53 | **151.97** | 152.93 |
| llama.cpp CUDA | 101.11 | 75.85 | 75.82 | **75.85** | 76.58 |

**Relative to llama.cpp**, CPU throughput rose 36.3% overall and 38.5% in decode. Tensor gained 100.4% overall and 99.7% in decode. Changes use the ratio of medians minus one. CUDA reference rates varied across trials. These results apply to this prompt.

CPU outputs first diverged at token 38 in each trial. One answer used “different colors” and the other used “different wavelengths”. Tensor and llama.cpp CUDA matched in all three. Neither prompt reused cached context. The abstract stopped early at EOS and is excluded from the percentages.

Our engine uses in-process timing. For llama.cpp we use server timings, dividing 64 by prompt plus generation seconds and 63 by generation seconds for decode. HTTP transport is excluded. Both requested 128 context positions. llama.cpp allocated 256. Timing boundaries and internal kernels differ.

[llama.cpp CPU](docs/benchmark/records/llama-cpu.json) · [llama.cpp CUDA](docs/benchmark/records/llama-cuda.json) · [Runtime log](docs/benchmark/records/llama-runtime.txt) · [Single-request script](docs/benchmark/llama-cpu.ps1)

## Windows CPU · Threads and active requests

Twelve projection threads served up to eight simultaneous requests. Threads split matrix work. A slot holds a request. The default [service](aios-inference/src/service.rs) supports eight slots. Each eight-request trial emitted 495 tokens. Median aggregate throughput reached 4.82× the single sky request, with a longer wait for the first token.

| Active | Aggregate tok/s | Median request decode tok/s | Median TTFT ms | Batch ms |
|---:|---:|---:|---:|---:|
| 1 | 21.49 | 22.08 | 105.63 | 2,978 |
| 2 | 31.57 | 18.28 | 178.29 | 3,516 |
| 4 | 57.71 | 16.91 | 372.31 | 4,142 |
| 8 | 103.65 | 15.45 | 697.28 | 4,776 |

![CPU concurrency and guest core sweep](docs/benchmark/cpu.svg)

**Windows CPU ran with native optimizations.** The [release build](docs/benchmark/records/cpu-build.json) used `-C target-cpu=native`. The [runtime log](docs/benchmark/records/cpu.txt) confirms AVX-512 VNNI, 2,545,867,520 bytes repacked in 16-row blocks, a pinned caller and zero GPU projection rows.

One stream means one active request. The [pool](aios-inference/src/host/cpu.rs) had 12 threads and capped small-batch projections at eight. With forecast width three, the sky prompt took 48 forwards and accepted 16 speculative tokens out of 64 in each trial.

## Windows GPU · Capacity and latency

![GPU throughput versus first-token latency](docs/benchmark/scale.svg)

| Active | Aggregate tok/s | Rate ÷ slots | TTFT P50 ms | TTFT P95 ms | TPOT P50 ms |
|---:|---:|---:|---:|---:|---:|
| 16 | 1,356.61 | 84.79 | 68.75 | 68.75 | 10.84 |
| 32 | 1,845.16 | 57.66 | 142.34 | 142.35 | 15.32 |
| 64 | 2,255.94 | 35.25 | 223.01 | 272.19 | 24.81 |
| 96 | 2,423.75 | 25.25 | 318.01 | 372.73 | 34.54 |
| 128 | 2,450.22 | 19.14 | 428.82 | 428.88 | 45.82 |

**128 was the largest width verified.** Each burst generated 8,124 tokens. The three runs delivered 2,503.72, 2,450.22 and 2,432.63 tok/s. Every width matched the [independent greedy token IDs](docs/benchmark/records/greedy.ids). The 128-slot backend reported 2.49 GB for weights and 3.36 GB for KV, excluding other VRAM allocations. Each percentile is computed within a trial and then summarized by the median across trials. Dividing total throughput by slots gives an average share of capacity.

- **Packed and Tensor.** Packed uses DP4A. Tensor uses INT8 Tensor Cores and fused operations. Their eight-request rates were 280.89 and 645.54 tok/s respectively.
- **Launch overhead.** The engine uploads page tables, rotary parameters, row selections and token IDs together. It gathers embeddings on device and replays CUDA Graphs. [Tensor counters](docs/benchmark/records/tensor.txt) recorded 10 graphs and 719 launches.
- **Forward work.** The engine reuses templates and fuses QKV projections. The 128-request runs made no speculative proposals.

## AIOS Classic · Independent 3 GiB CPU sweep

[Standalone program](aios-terminal/README.md) · [Cargo project](aios-terminal/Cargo.toml) · [Interactive boot trace](docs/benchmark/records/termuser.txt)

The [standalone EFI image](aios-terminal/src/main.rs) takes over after firmware boot services exit. It verifies weights from a separate raw model disk and uses 2 MiB page mappings, 26 MiB of scratch space and [SMP workers](desktop-c/src/arch/smp.rs). The boot partition contains only the EFI executable. No filesystem is mounted at runtime and there are no desktop, application or network services.

| vCPU | Sky TTFT ms | Sky decode tok/s | Sky overall tok/s | Abstract overall tok/s |
|---:|---:|---:|---:|---:|
| 4 | 391.25 | 13.47 | 12.62 | 10.16 |
| 8 | 246.28 | 15.27 | 14.64 | 12.53 |
| 12 | 245.06 | 14.84 | 14.25 | 13.16 |
| 16 | 228.49 | 14.94 | 14.33 | 12.63 |

This separate sweep used firmware timing without per-core probes. It is separate from the matched eight-vCPU comparison. The first run of the standalone 12-vCPU build delivered **14.95 and 13.53 tok/s** on the sky question and abstract. The table shows a separate sweep of the same disk in the order 4, 8, 16 and 12 vCPUs. Both 12-vCPU results are retained to show variability. Across five boots all 30 measured answers matched Windows CPU token for token. The terminal serves one request at a time. **The 2 GiB boot failed to load the model** with [insufficient-memory](docs/benchmark/records/termram.txt). The weights alone require about 2.33 GiB.

## Project engineering and analysis

These are implementation choices and calculations used in this project. Paged KV, SIMD, CUDA Graphs and speculative decoding are established techniques. No priority or patent claim is made.

1. **Workspace-scoped page sharing.** The engine shares complete immutable pages only when workspace, parent and token sequence match. A full hit also needs the verified next token at the exact prompt boundary. [Implementation notes](aios-inference/README.md)
2. **Budgeting a forward pass.** Reserve prefill and mandatory output positions first, then allocate remaining verification capacity across active requests. The input budget is 192 positions. Above 96 active requests, each gets its mandatory prediction first. [Scheduler](aios-inference/src/service.rs)
3. **Break-even test for auxiliary compute.** With baseline time `T₀`, baseline forward count `F₀`, net extra cost `δ` per round and target speedup `s`, the maximum affordable number of rounds is `Fmax = floor(T₀ / [s × (T₀/F₀ + δ)])`.

4. **Desktop capability records.** [AIOS-CAP/v1](desktop-c/src/aios_cap.rs) encodes an application action in a fixed 192-byte record with a CRC32 integrity check. The minimal terminal omits this application protocol.

## Reproduce

The reference uses llama-server (aa16847d7) bundled with Ollama and cuda_v13 for CUDA.

Use Windows x64, PowerShell 7, Rust (Windows build 1.100.1) and cached dependencies. The terminal requires the `x86_64-unknown-uefi` target. The tested toolchain warns about future ABI compatibility for the UEFI vector flags. Place the verified GGUF in `models/`. Run the commands sequentially.

```powershell
$env:RUSTFLAGS='-C target-cpu=native'
$env:AIOS_CPU_REPACK='1'
$env:AIOS_CPU_AVX2_ONLY='0'
$env:AIOS_CPU_NO_PIN='0'
$env:AIOS_CPU_FORECAST='3'
$env:AIOS_PINNED='1'
$env:AIOS_DISABLE_GRAPHS=$null
$env:AIOS_CPU_THREADS='12'
$model=(Resolve-Path './models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf').Path
cargo build --locked --offline --manifest-path aios-inference/Cargo.toml --release --features host --example report --example scale
$bin='./aios-inference/target/release/examples'
& "$bin/report.exe" $model cpu '1,2,4,8' 3
& "$bin/report.exe" $model tensor '1,2,4,8' 3
& "$bin/report.exe" $model packed '1,2,4,8' 3
& "$bin/scale.exe" $model --decode ./docs/benchmark/records/greedy.ids '16,32,64,96,128' 3
$run=Get-Date -Format yyyyMMdd-HHmmss
./docs/benchmark/llama-cpu.ps1 -Model $model -OutDir ./output/cpu-$run
./docs/benchmark/llama-cpu.ps1 -Cuda -Model $model -OutDir ./output/cuda-$run
```

Build the terminal in fresh directories. If the verified model disk exists, point `$disk` at it and skip its build step.

```powershell
$env:RUSTFLAGS=''
./desktop-c/scripts/build-qwen-disk.ps1 -Source $model -Destination ./aios-terminal/dist/terminal-model
$disk='./aios-terminal/dist/terminal-model/model.vmdk'
./aios-terminal/scripts/build-terminal.ps1 -ModelDisk $disk -OutDir ./aios-terminal/dist/terminal-live -Cpus 12
./aios-terminal/scripts/build-terminal.ps1 -ModelDisk $disk -OutDir ./aios-terminal/dist/terminal-test -Cpus 12 -Benchmark
```

Open the desired `AIOS-Terminal.vmx` with other VMs stopped. Enter submits, Esc cancels and Ctrl+Space toggles Pinyin. Interactive input is limited to 128 UTF-8 bytes and output to 96 tokens. The keyboard and workers poll, so the VM uses CPU even when waiting. The benchmark image runs the two prompts automatically. After `BENCH DONE`, run `node docs/benchmark/frames.cjs aios-terminal/dist/terminal-test/guest.log capture` with Node 20+ to export the screens. Use the live image for normal interaction.

Run `node docs/benchmark/weights.cjs` to inspect the local GGUF. Run `node docs/benchmark/verify.cjs` to check summaries, wide reference counts, guest traces and links offline. Run `./docs/benchmark/publish.ps1` with PowerShell 7 for a local bilingual HTML report.

[Desktop and kernel](docs/AIOS-Desktop-C-quickstart.md) · [Inference engine](aios-inference/README.md) · [3,200-case desktop suite](desktop-c/tests/dialog_suite/README.md) · [Testing](AIOS-TESTING.md) · [Roadmap](ROADMAP.md)

The original agent tests run with `cargo test --manifest-path desktop-c/Cargo.toml --test agent_harness`. The repository excludes local toolchains, GGUF weights, and VM disks. Signing keys in the tests are fixtures only.
