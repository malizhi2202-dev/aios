# AIOS Inference

The AIOS desktop adapter and this Cargo library compile the same Rust files. The default library uses no allocator or host runtime. The optional Windows x64 host build adds model verification, mapped I/O, CPU and CUDA placement, and profiling. No model server is used by the engine. The llama.cpp client and PowerShell script are comparison tools only.

## Model and limits

Only Qwen3-4B-Instruct-2507 Q4_K_M, SHA-256 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`. Offsets are fixed. Pass only a previously verified mapping to the low-level core. No weights are included. Keep the returned Model alive throughout a Runtime's use.

The default service processes up to 8 active requests per ServerEngine, up to 8 token positions per forward in the original modes, and 128 positions per request including the chat template and output. Input text is limited to 128 UTF-8 bytes. Output limits are 1–64 tokens. The default 1024-slot KV pool uses 4-token pages. Each submission reserves its worst-case capacity. Handle Admission::Busy by retrying after completion or cancellation. There is no unbounded queue. Request IDs are service-wide. Supply workspace IDs from an authenticated caller. Never alternate live services on the same resident runtime, or change the KV backend during a session.

A request shares only immutable complete pages within a workspace. A full hit also needs the verified next token at the exact prompt boundary. This is not answer replay. A speculative draft is checked by the model and discarded from the first mismatch. The single-request desktop entry uses Engine and the CPU path. Its ABI exposes only the single-request path.

The Packed and Tensor consoles use `Service::<0>::new_device` with GPU-owned KV.
Packed can store the three fixed chat header tokens once per service with
864 KiB of extra FP32 device KV. With less than 1 MiB of remaining budget
after private KV and weights, it keeps the original per-request header.
Only the header is public. User text and generations keep the workspace checks.

## Local console and tests

Use Windows x64 with a recent stable Rust toolchain. Set the AVX2 flag only on a supported processor. Run in this directory.

```powershell
$env:RUSTFLAGS='-C target-feature=+avx2'
$model=(Resolve-Path '../models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf').Path
cargo test --offline --no-default-features
cargo test --offline --all-targets --features host
cargo build --offline --release --features host --examples
& ./target/release/examples/ask.exe $model packed
```

Each line is a new prompt. The console reuses KV pages within this process and does not store prompts on disk. The tensor option enables INT8 Tensor Core projections for up to 192 prefill positions or 128 output positions per forward. The scheduler packs prefill, ordinary decode and speculative verification into one model pass per active step. It reserves the real inputs and mandatory output heads first. Requests with proposals share the remaining capacity one position at a time. When a batch contains multi-token prefill, verification can use the remaining space up to the larger of 64 positions and the next 32-position boundary covering required inputs plus one candidate per active request. The input budget is 192. Up to 96 predictions can include speculative tokens. Above 96 live requests each active request can make one mandatory prediction.

The tensor kernels use the same reduction order across widths. CUDA Graphs record the layer kernels once per width from 1 through 16 and at 32, 48, 64, 80, 96, 128 and 192 on Windows if the driver supports capture. Each tensor forward uploads the page table, rotary parameters, selected rows and token IDs in one message. The device gathers embeddings from the same packed Q6 rows used for the output head before graph replay. The tensor path fuses residual addition, RMS normalization and input packing. It also packs the SwiGLU result inside the gate kernel. Set `AIOS_DISABLE_GRAPHS=1` before opening the runtime for a direct-launch comparison. Leave it unset for the graph integration test.

For ordinary cold questions the wide backend uses spare input positions after the first generated token. Prefill and existing pattern, history and prompt matches take priority. Each request owns a 128-entry successor table seeded with adjacent prompt tokens. Each lookup checks up to three consecutive entries with wraparound, comparing the full token ID. A write updates an exact match or uses the first vacant entry. When all three positions are occupied by other IDs it replaces the home entry. Earlier duplicate keys within one update win. A later speculative pass can replace those hints. If a successor is missing, the request can reuse its previous prediction at the same position and resume lookup from there. A known stop, a self loop or a miss past the retained tail ends the chain. A discarded prediction can inform the next proposal, but only a new, causally verified greedy match can advance the committed KV prefix. The table goes away on completion or cancellation. It never crosses workspaces. The counters `forecast_proposed` and `forecast_accepted` count submitted and verified draft positions, respectively.

`Service::forecast_width` sets the total number of positions available for this path, including the real tokens. The default of 8 uses spare positions in one GPU tile. Setting it to 0 turns off cold lookahead. Values up to 16 allow a second tile, at a cost that may exceed the benefit for a full batch. The dedicated 9–16, 33–40 and 41–48 position projection kernels keep the same reduction order as the 1–8 and larger kernels. The original CPU service stays on the narrow path. With a single active request, a window of at least three guesses and a spare final column, the last guess repeats the preceding tentative token. A complete retained prediction is preserved. The original model verifies every token before it is emitted.

The service extrapolates repeated spans and varying decimal fields from the current answer. With history drafts enabled, one Service also keeps up to eight distinct completed outputs of more than four tokens in memory. Repeating an identical output within its workspace refreshes its position in the eviction order. Each entry holds a 64-bit fingerprint of the most recent prompt for that output. On a wide backend, matching the workspace, fingerprint and entire generated prefix can propose up to 31 tokens, limited by the remaining position and head budgets. These hints can start at the first output. A hash collision can make a guess wrong. It cannot bypass workspace matching or target verification.

When replay is unavailable, ordinary suffix proposals require at least four matching generated IDs in the same workspace. Equal-length matches contribute only their common continuation. On a wide backend the initial suffix probe is capped at seven positions until eight IDs have been generated. After one rejected history span, replay stops and suffix probes shrink to at most three guesses. After two rejections history stops for that request. Set `history_drafts = false` before the first request to disable this history. Drop the Service to discard its contents. A full model verification must match each proposed token before reuse. Kernel reduction order and activation quantization may change the selected token compared with other implementations.

Use cpu for CPU only. auto measures split ratios for eligible projections and supports RAM and file staging. resident uses CUDA FP32 intermediate activations with the shared output-head normalization. packed uses per-32 signed 8-bit activations and DP4A with Q4_K and Q6_K weights. All GPU-resident modes require Service, enough CUDA memory and compatible drivers. They use the same page scheduler but do not trigger tiering or dynamic CPU splitting. Numerical equality is workload dependent.

For performance comparisons, build the `workload` example with `--features host`
for both versions. The [Windows workload guide](../docs/benchmark/inference-sets/README.md)
describes fresh question sets, paired runs, and replay of archived inputs.

## CPU-only inference on Windows

`Runtime::open` with `Policy::Cpu` skips CUDA initialization. Projection rows run on persistent threads, including the calling thread. The default is the smaller of 12 and the available logical CPU count. Set `AIOS_CPU_THREADS` before opening a CPU runtime or use `Runtime::set_cpu_threads` between requests. Values from 1 through 64 include the caller. A value of 1 runs the original serial row loop. `Runtime::cpu_threads()` returns the configured count. Small blocks can use fewer threads. The separate file reader is excluded. Idle workers block on bounded channels.

Each worker uses the same shared Rust projection kernel and visits each row's 256-weight blocks in the original order. On AVX2 builds, groups of four positions in a 4- or 8-position batch reuse unpacked Q4_K or Q6_K coefficients. With one position the ordinary dot product is used. This does not enable the wide GPU forecast path. The freestanding guest still calls the original single-request CPU entry point without host threads.

The CPU RAM budget selects matrices to access through the verified read-only model mapping. There is no full heap copy of these weights. `mapped_bytes` counts the logical matrix ranges served there, not physical working set size. Windows can evict mapped pages. Matrices outside the budget still use the prefetched file blocks. `file_bytes` includes repeated reads and can include OS cache hits. `ram_bytes` counts separate heap copies for staging.

```powershell
& ./target/release/examples/ask.exe $model cpu
# Counts, measured rounds per count, prompt index (0–7), token limit, mapped budget in MiB.
& ./target/release/examples/cpu.exe $model 1,4,8,12,16 3 0 64 3000
$env:AIOS_QWEN_FILE = $model
cargo test --offline --release --features host --lib mapped_cpu_and_prefetched -- --ignored --nocapture
```

The CPU sweep warms up each count with up to eight generated tokens, creates a fresh service per round, times from submission, and checks all measured IDs against the first measured answer. It asserts zero GPU rows and weight bytes. `decode_tps` covers the intervals after the first output, while `total_tps` includes prompt processing. Hardware, memory bandwidth and competing applications affect the best thread count.

## Tensor concurrency sweep

The original `Service::new` and `ServerEngine` retain eight active slots. To run a larger GPU batch, use `Runtime::open_tensor(path, max_active, vram_mib)`, `tensor_state()`, then `TensorService::new_tensor(&mut state, model.bytes(), &rt)`. Submit multiple requests before calling `step`. The caller provides authenticated workspace IDs and owns any waiting queue. See [the runnable example](examples/scale.rs).

The Tensor service supports 8 through 128 active slots. Each slot has a 128-token context including up to 64 output tokens. Each FP32 KV position takes 36 layers × 2 vectors × 1024 elements × 4 bytes. Through 48 slots the runtime requires full capacity. Above 48 slots the device pool uses the available budget after weights and scratch, up to 128 positions per slot, with a minimum of 64 per slot on average. Opening fails if the minimum cannot fit. No duplicate host KV array is allocated.

Admission reserves enough four-token pages for the actual input and the entire requested output limit. Under pressure the scheduler counts referenced physical pages and credits exact, already pinned prefix pages in the same authenticated workspace. Cached pages without a live reference still cost a page on acquisition. Matching and the capacity check precede any reference-count updates. A full slot table or insufficient free pages returns `Admission::Busy` before issuing work. Keep the request queued and retry after a completion or cancellation. The peak simultaneous count depends on prompt and output lengths. `resident_kv_bytes()` includes the three physical template positions on tensor runtimes. Only private pages count toward `tensor_kv_capacity()`. A high slot limit does not guarantee enough memory for that many maximum-length requests.

```powershell
cargo build --release --offline --features host --example scale
& ./target/release/examples/scale.exe $model
# Optional single stage with the same reference check
& ./target/release/examples/scale.exe $model 48
# High concurrency or one wide stage
& ./target/release/examples/scale.exe $model --wide
& ./target/release/examples/scale.exe $model 128
```

The default 5120 MiB sweep generates independent greedy responses to 48 different questions. Each width then uses its own runtime and the same model. An untimed admission check exercises the configured limit, cancellation authorization and immediate replacement. After warm-up there are three timed pairs at each width. Each pair processes the same set of 96 requests in two ways.

- `waves` splits the requests into groups of 8, 16, 32 or 48. A group arrives after its predecessor finishes. The service starts empty for each group.
- `burst` puts all 96 in the caller queue at time zero. The caller immediately fills newly released slots, using a distinct workspace per request.

Each row checks output IDs against the independent AIOS reference and records the actual active peak, iterations with a full batch, and model forwards. Input reuse and workspace history hits must be zero. Queue time ends when submission starts, TTFT ends at the first token, and end-to-end time at completion. Both latencies include the caller queue. All timings use milliseconds except the total seconds field. Throughput counts generated tokens divided by the sum of timed group durations, excluding model loading, service initialization, reference generation and post-run checks. Use the median of the three rows for each metric separately.

### Wide sweep

`--wide` tests 64, 80, 96 then 128 slots with a 6144 MiB ceiling subject to the CUDA device reserve. The example prepares 128 independent greedy responses with speculation disabled. At each width the `fixed` control uses the same expanded page pool and output buffers with the earlier fixed prompt quotas, projection shapes and graph widths. The `waves` rows repeat the same single wave of distinct questions with wide optimizations enabled. Compare these two rows **within** a width. The `burst` rows submit all 256 requests at time zero, each in a separate workspace. Compare these rows **across** widths. Each configuration warms up separately. A width number can replace the flag for an individual stage.

On the host tensor backend, both `Service` and `TensorService` compute the three fixed chat header tokens once in the first timed forward. Each layer stores them beyond the private page pool. A single initial request pays its usual full prompt cost. Later requests in that service can skip the header even after an idle period. The runtime reserves 1 MiB recovered from scratch, of which the FP32 header uses 864 KiB. Every user token, including the fourth token in the first page, keeps workspace-scoped page ownership. The choice is stable across cancellations, idle periods and refills. `template_saved` counts skipped header rows separately from radix hits. `evaluated_positions` counts every physical row, including rejected proposals.

With more than 48 live requests, `adaptive_prefill` gives every active stream at least one input position and fills unused positions up to 192. It estimates how many positions early decoders would consume in subsequent passes. If fair allocation would exceed that budget, spare positions go to the longest remaining prompts first. When prompt work can finish in two passes, the scheduler favors shorter remaining prompts if the new decoders will fit alongside the last prefill pass. `first_p50` and `first_p95` count the forward pass on which the first token arrived, measured from the start of each wave or burst.

`peak` measures admitted requests, `decoders` counts the largest number consuming a generated token in the same forward and `retries` counts page-pressure retries. All rows require identical token IDs to the isolated AIOS outputs. The example also checks over-admission, cancellation scope, replacement and a long-input reservation probe at 128 slots.

### Mixed precision on the Windows CUDA tensor backend

The projection override applies to the seven attention and MLP matrices in each selected transformer block. The embedding and output head retain the model's tied Q6_K weights. Other blocks keep the original Q4_K/Q6_K layout with INT8 tensor inputs. Norm parameters, residuals, attention accumulation and final rescaling use FP32. Converting a quantized checkpoint to more bits cannot recover the pre-quantization values.

The optional argument is `K[/V][+W/A[@start..end]]`. A single cache format applies to both K and V. Each field accepts `fp32`, `fp16`, `bf16`, `fp8`, `fp4`, `int8` or `int4`. Layer indices are zero-based with an exclusive upper bound. Omitting a range after W/A changes all 36 blocks. A plan must fit the available budget including scratch and minimum KV pages. Full FP32 or FP16 weights do not fit this laptop's budget. Start with one or two blocks.

```powershell
& ./target/release/examples/ask.exe $model tensor fp16/int8
& ./target/release/examples/ask.exe $model tensor 'fp16/int8+fp8/fp8@0..2'
& ./target/release/examples/ask.exe $model tensor 'fp16+int4/fp16@4..5'
```

Rust callers can parse the same spelling as `precision::PrecisionPlan` and pass it to `Runtime::open_tensor_with_precision(path, slots, budget_mib, plan)`. Plans are immutable for the lifetime of a runtime. CPU and guest math are unchanged. The console rejects a plan in non-tensor modes.

| W/A override | GPU product and accumulation |
| --- | --- |
| FP16/FP16 or BF16/BF16 | Corresponding Tensor Core products, FP32 accumulation |
| FP8/FP8 | E4M3 MMA with FP32 accumulation on SM 8.9 and above, decoded FP32 on older supported devices |
| Both drawn from INT8, INT4 and FP4 | Signed INT8 MMA, INT32 group dots and FP32 rescaling. Doubling E2M1 levels gives exact integer codes |
| Other pairs | Decoded FP32 fused multiply-add |

FP8 uses E4M3FN and FP4 uses E2M1. Each 32-element low-bit group carries one FP32 scale. Integer groups use symmetric signed values. These are internal layouts for this pinned GGUF, without NVFP4 or MXFP4 checkpoint import. The static KV data per token across all 36 layers is 288 KiB for FP32, 144 KiB for FP16/BF16, 81 KiB for INT8/FP8 and 45 KiB for INT4/FP4. An asymmetric pair uses the mean of its two symmetric sizes. Low-bit modes can alter greedy answers. Test the intended workload against an independent reference before choosing one.

### KV storage and per-stream speed

`Runtime::open_tensor` keeps FP32 KV by default. To opt in to FP16 KV use `Runtime::open_tensor_with_kv(path, max_active, vram_mib, host::KvStorage::Fp16)`. Keys and values then use 144 KiB per token across 36 layers instead of 288 KiB. Attention still accumulates in FP32. Rounded keys and values can change generated tokens and even response lengths. Changing formats requires opening a new runtime and service. A larger number of positions can fit in the same memory budget, so the actual reserved bytes need not decrease by half.

Grouped attention shares KV loads among four query heads. With default projections, uniform FP32, FP16 and INT8 caches use grouped attention from 16 input positions. Smaller batches use direct attention except for 6–8 positions with FP32 KV. That path saves the value offsets in block-local memory during the key scan and unrolls eight loads at a time, keeping FP32 accumulation in causal order. Other cache layouts and converted blocks use grouped attention. Tensor projection tiles pair the two packed words consumed by each lane. Both attention variants directly quantize their per-warp results into the projection input. The pack kernels pad partial tiles with zeros and only real positions are written to the output.

The default tensor layout keeps each Q4_K group of 16 rows by 256 columns in 2,304 bytes. In each row pair the four 6-bit scale and minimum codes occupy 24 bits across 16-bit and 8-bit planes. The conversion preserves both original FP16 factors per row. Q6_K still uses 3,360 bytes for the same shape. Across 253 matrices the default layout holds 2,489,934,720 bytes, plus 784,384 bytes for norms. The ignored GPU test `packed_q4_preserves_all_scale_codes` checks each possible 12-bit pair in both row positions and verifies the full model allocation.

For 1–8 positions with the original packed matrices, each transformer layer launches Q, K and V together. The 384 blocks share a single packed activation tile per group of 32 input channels. Blocks 0–63 compute V, 64–319 compute Q and the last 64 compute K. Each projection still has its own destination. V uses the original Q4_K or Q6_K for that layer. This saves 72 kernel launches per such forward without changing the logical weight byte count. One-tile projections give streaming load hints for integer weights. Standalone Q6_K and the narrow vocabulary head unroll two superblocks at a time. The ignored GPU test `narrow_qkv_matches_separate_projections` compares raw float bits and padding at every width from 1 to 8, then times the two launch strategies separately.

In the wide configuration, 65–80, 81–96 and 97–128 input positions use 80-, 96- and 128-column tiles. The eight warps keep a packed weight fragment across all column groups and reduce the accumulators in two waves using at most 32 KiB of shared memory per block. Prefills of 129–192 positions use two tiles. Narrow configurations retain the original projection shapes.

At every service width, the GPU normalizes selected rows and packs the 13-bit rounded values directly into tensor input groups. Each group of 16 vocabulary rows emits a score and a global token ID. The final reduction keeps the smallest ID on ties and excludes masked and padded rows. The test-only numerical audit reprojects the preserved input to inspect dense scores on the first mismatch. For 129–192 input positions, the two prefill column tiles for a weight row are adjacent in the grid, so the second tile can reuse cached data. The default 22 MiB tensor workspace includes 15 MiB shared by non-overlapping projection phases, 1 MiB for metadata, 2 MiB for hidden rows and 3 MiB for packed inputs. Projection overrides reserve 8 MiB for input groups, for a total workspace of 27 MiB. Dense reference tests allocate their own output buffer. KV and the driver's other allocations are separate.

Run the checks below with fresh output filenames. Capture writes the token IDs of the 128 built-in questions, fails if the file exists and never receives production prompts. Use the same FP32 reference file across builds for an exact comparison. Generate an independent greedy reference for each additional plan. Only a non-default plan with the explicit `-drift` suffix permits output differences. It logs the first differing index for each mismatch and is ineligible for strict throughput claims.

```powershell
$scale = './target/release/examples/scale.exe'
& $scale $model --capture greedy.ids fp32
& $scale $model --decode greedy.ids 1,64,80,96,128 3 fp32
& $scale $model --decode greedy.ids 1 3 fp32 8
& $scale $model --shared
& $scale $model --capture half.ids fp16
& $scale $model --decode half.ids 1,128 3 fp16
& $scale $model --decode greedy.ids 1,128 1 fp16-drift
# Compare forecast windows on 16 isolated questions starting at offset 0.
# Each window reuses a loaded model. Use forward counts to screen proposals.
& $scale $model --decode greedy.ids sweep-8,6,4,2 16 0
& $scale $model --decode greedy.ids 128 1 "fp16/int8+fp8/fp8@0..2-drift"
```

Trial zero warms up the selected width. Each timed single-stream trial runs eight questions sequentially with a fresh service for each. A multi-stream trial submits a full wave of distinct questions, one per workspace. Only completed outputs are checked against the reference. `slot` is end-to-end output tokens per second divided by concurrency. `tpot50` is the median request's mean gap after the first token in ms. `gap95` is the 95th percentile of individual token gaps. The `--shared` probe separately compares isolated and repeated workspace prefixes to a greedy answer in each storage format.

An optional zero-based prompt offset follows the storage format. Offset 8 selects questions 9 through 16 for a timed single-stream trial. `proposed` and `accepted` cover all draft sources, including the `forecast` and `matched` subsets. Divide accepted positions by proposed positions only when the denominator is positive. Check forward counts and elapsed time alongside this ratio.

`matrix_bytes` counts packed projection weights once per forward, skipping the output matrix if no heads were selected. `tiled_bytes` also counts repeat projections over different column tiles. Both counters exclude embeddings, norms and KV. Cache effects and memory transactions require separate hardware counters. The ignored GPU test `packed_matrix_throughput` sweeps all 253 resident matrices. Width zero scans the packed bytes with a checksum. Positive widths time projections with a prepared input, outside CUDA Graphs. The output head is capped at 128 rows of input. Trial zero is a warm-up.

## Matched comparison

Use the saved measurements in `../logs/qwen-service`. The commands below only run AIOS and read local reference files. Leave the reference files unchanged. The score includes the frozen vLLM and SGLang bandwidth and weight estimates documented in `../docs/AIOS-Qwen-concurrency.md`. They are excluded from the measured ratios. Each timed trial starts with a cold prompt cache. Run measurements sequentially.

```powershell
$dir=Join-Path $PWD 'target/measurement'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$baseline=(Resolve-Path '../logs/qwen-service/stream').Path
foreach ($test in 'tensor-check','tensor','tensor-stress','packed-check','check','tier','cpu') {
    & ./target/release/examples/accept.exe $model $test $baseline *> "$dir/$test.log"
    if ($LASTEXITCODE) { throw "$test failed" }
}
& ./target/release/examples/score.exe "$dir/tensor.log" $baseline
```

The tensor-stress mode continuously replaces completed requests until 128 independent workspaces have finished with a maximum of eight active at once. It checks each 16/32/48/64-token output against its matching prefix from the 8-way reference.

The comparison checks exact output IDs, 24 input tokens, 64 output tokens, cold cache, concurrency 1/2/4/8 and three trials after warm-up. The reference includes local HTTP while AIOS measures in-process service events. The score is a diagnostic, not evidence of production-scale concurrency or a matched comparison with online results. Rebuild both resident.ptx and fp8.ptx after editing resident.cu by adding the NVRTC directory to the current process PATH and running the build_ptx example with the absolute path of the NVRTC DLL from this directory. No NVRTC runtime is needed to execute the checked-in PTX.

## Additional verification

```powershell
$env:AIOS_QWEN_FILE=$model
$env:AIOS_AUDIT=(Resolve-Path '../logs/qwen-service').Path
cargo test --offline --release --features host --lib host::gpu:: -- --ignored --nocapture --test-threads=1
& ./target/release/examples/ablation.exe $model "$env:AIOS_AUDIT/whole"
& ./target/release/examples/ablation.exe $model --fresh
& ./target/release/examples/ablation.exe $model --forecast
& ./target/release/examples/continuation.exe $model
```

The prefix audit reads archived input IDs from `probe` and complete response IDs from `whole`. The historical question stream omitted some initial IDs of multi-token UTF-8 characters. Only use complete responses to test those prompts. The continuation benchmark compares the same engine with the history feature off and on. Each pair has the same KV policy and runs in a fresh Service. It measures the second request only.

The ablation example alternates greedy and speculative runs. With `--fresh` it runs eight separate questions individually and together with empty caches. With `--forecast` it keeps the other speculative methods enabled in both arms and only changes cold lookahead. This also tests one mixed batch with output limits of 16, 32, 48 and 64 tokens repeated twice. The optional final integer after the reference directory or flag sets the forecast width. The sequential rate is the median over three trials of total tokens divided by the sum of individual request times. Fresh questions have no external reference. Exact equality there compares AIOS modes only.

The continuation example compares alternating history-off and history-on runs with identical KV reuse. It checks all output IDs, including eight simultaneous repeated questions, a mix of edited and unchanged prompts, and replay under different workspace identities. Timing covers the second wave only. Compare these rates with each other, separately from cold-cache performance.

The GPU suite checks identical inputs across matrix rows and widths, direct versus graph launches, and staggered batches versus independent greedy requests. The question benchmark reports request TTFT and end-to-end latency, per-request time per output token excluding the first token, and per-gap ITL. Each end time is the delivery time of the last generated token. Single-token responses have no TPOT.

The matrix test runs DP4A and the tensor kernel on identical activations. It needs extra VRAM to hold both layouts. Normal tensor inference streams the conversion through scratch storage and retains a single weight layout. At the first output difference, the audit test re-scores the three leading GPU candidates using the captured hidden vector and original GGUF rows. It does not recompute earlier layers or the full vocabulary. The question test separates speculative on/off equality from output agreement with llama.cpp. Do not treat unequal decoded answers as an exact throughput win. All tests run on the host. No external models or prompts are used by the draft algorithm.
