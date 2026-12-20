# AIOS Inference

[Windows 纯 CPU 实测成绩](../README.md#windows-cpu-benchmarks) · [按模型配置并复测](#windows-cpu-setup) · [实验台账](../docs/benchmark/EXPERIMENTS.md)

The AIOS desktop adapter and this Cargo library compile the same Rust files. The default library uses no allocator or host runtime. The optional Windows x64 host build adds model verification, mapped I/O, CPU and CUDA placement, and profiling. No model server is used by the engine. The llama.cpp client and PowerShell script are comparison tools only.

## Qwen4 CPU host library

The Windows x64 [Qwen4 example](examples/qwen4/main.rs) calls
[host::qwen4](src/host/qwen4/mod.rs), which uses the host worker pool
and GGML row decoder to run a single text stream on Qwen4-35B-A3B. It requires
AVX2, FMA, F16C, Node.js and trusted local weights. Run these commands from
the **repository root** in PowerShell. The one-time pack writes 34.66 GiB
to a new directory. Keep the original 33 safetensors shards for the BF16
n-gram tables, convolutions and normalization weights.

```powershell
$env:RUSTFLAGS='-C target-cpu=native'
cargo build --manifest-path aios-inference/Cargo.toml --offline --release --features host --example qwen4
$exe = 'aios-inference/target/release/examples/qwen4.exe'
if (!(Test-Path output/qwen4-q8-v1)) {
    New-Item -ItemType Directory -Force output | Out-Null
    & $exe pack models/qwen4-parts output/qwen4-q8-v1
}
& $exe verify models/qwen4-parts output/qwen4-q8-v1
node tools/qwen4-cpu.cjs '--ask=How does a CPU cache work?' 128 48
```

Use `--ask=` for streaming or pass a plain prompt for per-position logs. The
last two arguments set the output limit and cached experts per layer (0–96).
The default 48 slots need 5.98 GiB for the expert payload. With 16 GiB
available before launch, the 88-slot configuration tested on the 8945HX is
`node tools/qwen4-cpu.cjs '--ask=How does a CPU cache work?' 128 88`.
Its expert payload is 10.96 GiB, plus alignment, dense weights and runtime
state. Reduce the slot count if the OS is paging. Each request starts with fresh
attention and convolution state by default. The decoder keeps weight caches and
optional tuning statistics in process. It can also clone a verified public header
snapshot. The adapter implements the single-user text template with thinking off.
Prompt plus output is capped at 2048 tokens, within the indexer budget. It
uses greedy decoding and Q8_0 blocks in a local tensor cache, with FP32
activations. Vision, longer contexts, the server and the guest are outside
this example. See the [initial measurements](../docs/benchmark/inference-sets/records/0026-qwen4-q8/README.md)
and [expert I/O comparison](../docs/benchmark/inference-sets/records/0027-qwen4-io/README.md).

The CPU pool defaults to eight workers including the caller. On compatible
native builds the Q8 kernel uses AVX-512 with the same reduction order as
AVX2. Twenty-four file readers service gate/up and down projections independently
for eight demand slots, two predicted slots and two second-position slots. With at least eight cache
slots, the decoder predicts from the pre-attention residual on layers 2–39
(zero-based), then uses the full post-attention router to choose every
expert. Speculative reads can increase SSD traffic. Set
`$env:AIOS_Q4_BUFFERED='1'` for filesystems without Windows unbuffered I/O.
`AIOS_Q4_THREADS` overrides the compute worker count. `AIOS_QWEN4_EXE`
selects a previously built local executable for comparisons.

### Optional CPU draft and verification

The default is single-position decoding. To run the experimental MTP path,
use the same build and main cache as above. Pack the separate 869 MiB draft
cache once. The draft has its own layer of up to 256 cached experts. Allow
extra memory for those weights and about 60 MiB for rollback of recurrent state.

```powershell
if (!(Test-Path output/qwen4-mtp-q8-v1)) {
    & $exe pack-mtp models/qwen4-parts output/qwen4-mtp-q8-v1
}
& $exe verify-mtp models/qwen4-parts output/qwen4-mtp-q8-v1
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
try {
    node tools/qwen4-cpu.cjs '--ask=How does a CPU cache work?' 128 88
} finally {
    $env:AIOS_Q4_MTP=$null
}
```

Only the draft scores a shortlist of 40,960 rows from the English and
Chinese vocabulary regions. A top-two margin below 1.5 selects a normal
target step. For a pair the target scores the full vocabulary twice with
shared matrix reads. On mismatch it discards the second position, including
its KV entry, convolution history and recurrent updates. A `bonus=1` line
records the second confirmed ID released in the same iteration. Timings for
the pair are charged to the first ID. The statistics for expert reads cover
the target only. See the [CPU diagnostics](../docs/benchmark/records/qwen4-pair-20261218/README.md)
for the separate teacher-forced replay and real generation results.

## Shared CPU optimizations and model-specific guides

The [guide](src/host/guide.rs) trains on hidden states and confirmed next IDs from
an offline CPU teacher. Each class contains a 1024-bit signed prototype, a support
count and a label. The binding checks the GGUF file or the Qwen4 cache manifest,
configuration and tokenizer. Verify the source cache separately. Calibration
must use independent inputs. Use a new output filename for each run.

```powershell
$env:RUSTFLAGS='-C target-cpu=native'
cargo build --manifest-path aios-inference/Cargo.toml --offline --release --features host --example guide --example qwen4
$data='docs/benchmark/records/cpu-common-20261218'
node tools/cpu-prepare.cjs models/qwen4-parts "$data/calibration.tsv" output/my-35b.bin
$env:AIOS_CPU_GUIDE='output/my-35b.bin'
node tools/qwen4-cpu.cjs '--ask=What makes a CPU cache useful?' 64 88
$env:AIOS_CPU_GUIDE=$null

$model='models/Qwen3-0.6B-Q4_K_M.gguf'
node tools/cpu-prepare.cjs $model "$data/gguf-fit.tsv" output/my-06b.bin
& aios-inference/target/release/examples/guide.exe check $model "$data/gguf-check.tsv" output/my-06b.bin
```

Qwen4 uses the seven-column prompt set format with a per-row output limit.
The GGUF adapter takes one space-separated list of tokenizer-specific prompt
IDs per line. Its [GenericModel methods](src/host/generic_guide.rs) adjust
draft depth between 1, 3 and 7. Manual Qwen4 speculation verifies one draft.
The automatic path can verify up to four drafts. Only target-confirmed IDs count.
The shared layout derives feature width, vocabulary size and expert slot
costs from loaded metadata. New architectures still need a compatible forward
pass, tokenizer and state rollback. No change to the guest or service defaults.

Set options before starting a new process. All additional experiments are opt-in.

| Option | Scope |
| --- | --- |
| `AIOS_CPU_HEADER=1` | Qwen4 public chat header only. Supported in both `decode` and `waves` (including joint MTP). Use multiple prompts via `--set=FILE` to see hits. |
| `AIOS_CPU_Q8_VNNI=q16` | Qwen4 Q8_0 AVX-512 VNNI (`dpwssd` Q8×Q15). Enabled by default in `decode`/`waves` on AVX-512 VNNI CPUs; set `off` for FP32 `wide_dot`, `q8` for diagnostic `dpbusd`. |
| `AIOS_CPU_WAVE_DEPTH=auto` | Qwen4 `waves` joint MTP depth. Default `auto` uses 1–4 dynamic steps when 1 lane is active and 1 step when 2+ lanes are active; set `1..4` to override. |
| `AIOS_CPU_RESIDUAL_DIR` | Explicit residual mixed-precision cache path (applied to all widths when set; `off` disables). When unset, 1/2/4-way stay full Q8_0 and 8-way+ auto-enables matching local residual cache with retained corrections if present. |
| `AIOS_CPU_WEIGHTS=q4` | Force full Q4_0 weights across all 716 main tensors and MTP (`pack-q4` / `pack-mtp-q4`), enabling AVX-512 VNNI Q4_0 kernels and up to 256 expert slots per layer. Default is `q8`. |
| `AIOS_CPU_KV=fp16` | Qwen4 target KV only. Keep FP32 for the reference run. |
| `AIOS_CPU_PACK_DRAFT=1`, `AIOS_CPU_ADAPT=1` | Qwen4 native MTP 16-row VNNI shortlist on compatible CPUs and feedback-based verification threshold. |
| `AIOS_CPU_EXPERT_MIB`, `AIOS_CPU_REBALANCE=1` | Additional cap on expert payload, excluding dense and runtime memory. Optional layer redistribution needs a positive slot count divisible by eight. |
| `AIOS_CPU_TILE_MODE=matrix` | Time alternatives per matrix or shape. Q8 varies projection workers. GGUF tunes wide Q4/Q6 kernels on VNNI. |
| `AIOS_CPU_BATCH=16` | GGUF concurrent admission on VNNI, 8 by default and at most 64. Larger values increase scratch memory. |
| `AIOS_CPU_TILE_MODE=share` | GGUF shared Q4 unpack on eligible wide groups. |
| `AIOS_CPU_FFN_PIPE=stream` or `all` | GGUF native dense FFN stream. The latter also expands eligible Q4 weights and varies tile width, increasing memory. Pipe modes disable online tile selection. |

For repeated Qwen4 chat prompts, start with just the native MTP cache and
`AIOS_CPU_HEADER=1`. [Run 0029](../docs/benchmark/inference-sets/records/0029-cpu-common/README.md)
measured 10.14 t/s for this combination and 9.06 with the additional guide,
draft repack, adaptive threshold and matrix tuning. See the
[cross-model checks](../docs/benchmark/records/cpu-common-20261218/README.md)
for calibration, precision and output comparisons.

### Automatic CPU decoding

Use the native host build above. Run from the repository root with trusted
local caches. For a short trial in a fresh PowerShell session use

```powershell
$env:AIOS_CPU_AUTO='1'
try {
    node tools/qwen4-cpu.cjs '--ask=Explain how a CPU uses virtual memory.' 256 88
} finally {
    $env:AIOS_CPU_AUTO=$null
}
```

The Node launcher enables the public header unless explicitly disabled and
discovers the existing MTP cache at `output/qwen4-mtp-q8-v1` and the guide at
`output/common-cpu-v1/guide.bin`. Explicit paths take precedence. Absent
resources remove the corresponding choices. A mismatched guide fails its
binding check. With neither predictor available the decoder stays greedy.
Run several prompts in one process with `--set=FILE` for calibration across
requests. Plain prompts without `--ask=` show per-step policy and shared
expert counts. The `winner` field reports the retained policy, even during
exploration. The first decision requires six eligible calls per choice.

The [scheduler](src/host/scheduler.rs) starts with each loaded model. It
measures interleaved blocks of real decode work, including failed guesses,
rollback and state maintenance. It divides elapsed time by confirmed IDs,
skips prefill and forced final positions, and retests after 384 eligible calls.
The first switch requires over 3% lower cost than the baseline. With seven
options, a full cycle spends 42 of 426 eligible calls on exploration. Short
runs can have a much higher share, particularly with an empty history.

Automatic Qwen4 and guided GGUF runs checkpoint the selected policy, cursor
and window counters under `output/cpu-policies` at request boundaries. A
restart continues the probe or uses the retained policy for the remaining
hold interval. The file contains no token IDs, prompts, expert routes or KV.
The [history key](src/host/scheduler/history.rs) includes a CPU signature,
parallelism, kernel and policy version inputs, model and guide fingerprints,
precision, and settings such as depth and cache limits. Invalid records trigger
fresh calibration. A write failure leaves inference active. Use separate
directories for concurrent writers to avoid overwriting each other's progress.

| Setting | Behavior |
| --- | --- |
| `AIOS_CPU_POLICY_DIR` | Override the local directory. Use `off` to disable reading and writing. |
| `AIOS_CPU_DRAFT_MAX` | Qwen4 draft cap from 1 to 4, default 4. Confidence and remaining output space can shorten the chain. |
| `AIOS_CPU_LATENCY_MS` | Qwen4 automatic scheduling uses a soft per-call target of 240 ms by default. Set 0 to disable both latency penalties and latency-based depth limits. |
| `AIOS_CPU_ROLLING=0` | Disable extra expert lookahead beyond the second position. |
| `AIOS_CPU_DOWN_COLUMNS` | Optional local directory containing transposed backbone expert Down weights for Qwen4 decode. Unset by default. |
| `AIOS_CPU_LAYOUT_AUTO=1` | With a verified column directory, select a row or column Down file on each backbone expert read. The default with a column directory is fixed columns. |

Check the startup fields `history`, `initial` and `cursor`. A hit during
calibration can still show probes. Each measured line includes `probing`,
`attempted`, `accepted` and `lookahead` (additional scheduled reads).
For Qwen4, ranking adds half the time above the target before dividing
by confirmed IDs. Reported timings remain raw. The decoder tracks the
conditional hit rate through the first miss and the average call time for
each depth within the process. It can stop early on weak prefixes
(`depth_stop`) or slow depths of three or four (`late_stop`). It retries
every eighth suppressed extension. The target is part of the policy key.

With native MTP and a depth cap above one, Qwen4 can adjust the retained
mode's chain depth every eight verifications that had proposals. At least
seven successful single drafts and at most one late call allow extensions.
Acceptance below two thirds, three late calls, or a cost per confirmed ID
over 5% above recent single drafts with a rejection restore single drafts.
A retained chain mode retries after three suppressed windows. The short
window resets at full probes and on restart. It leaves the saved policy
and probe order intact. Check `fast` on startup, `extend` for permission to
extend the current draft and `shift` for the change following this call.
Use `node tools/qwen4-policy-check.cjs LOG` to validate transitions.

Qwen4 compares native MTP, ordinary decoding with shifted cache maintenance,
guide agreement, VNNI draft projection, expert sharing, recursive MTP and a
combined mode where supported. Recursive MTP feeds the first draft block's
output back into that block. The target scores up to five positions, then
discards the suffix after the first mismatch and rebuilds draft KV from
confirmed hidden states. Shared and Combined batch dense expert projections
and group matching routed experts across up to five positions. Chain also
uses this path for two or more drafts with at least eight cache slots.
`shared` counts reused routed results and `shared_later` counts the subset
from the third position onward. The first position queues missing expert
reads before running the dense batch. After routing, the decoder alternates two pairs of
read lanes to fetch missing experts for the next position. Each additional
draft can require another recurrent snapshot of about 60 MiB. Automatic
decoding controls draft packing and confidence
instead of using the manual switches for those two settings. KV precision,
expert memory limits and matrix tuning remain explicit for the entire run.

#### Experimental Qwen4 column cache

Use a fresh output directory and a trusted, verified base Q8 cache. These
commands run from the repository root with a host build of the Qwen4 example.

```powershell
$exe='aios-inference/target/release/examples/qwen4.exe'
$columns='output/qwen4-columns-v1'
& $exe pack-columns models/qwen4-parts output/qwen4-q8-v1 $columns
if ($LASTEXITCODE) { throw 'Column packing failed' }
& $exe verify-columns models/qwen4-parts output/qwen4-q8-v1 $columns
if ($LASTEXITCODE) { throw 'Column verification failed' }
$env:AIOS_CPU_DOWN_COLUMNS=$columns
$env:AIOS_QWEN4_EXE=$exe
node tools/qwen4-cpu.cjs 'How does a cache work?' 64 88
$env:AIOS_CPU_DOWN_COLUMNS=$null
```

Packing needs 11.25 GiB of additional space. It checks the original Down
digests and writes the manifest last. Explicit verification hashes every
output layer. Decode checks the source manifest binding, format and lengths
at startup. Keep the original Q8 cache for all other matrices. Each main
expert uses 3,407,872 bytes with expanded FP32 scales, up from 3,342,336.
The draft model keeps its original layout. All 512 channels participate.
The accumulation order changes and near ties may yield different IDs.
The two layouts have separate tuning histories.

Automatic layout selection also uses a separate policy key. Its per-layer,
per-expert and verification-width statistics are process-local. It accounts
for compute time and a fraction of overlapping read latency. A cache hit
always reuses the resident layout. The expert MiB limit assumes the larger
layout. Check `hybrid=true` at startup and compare `row_reads`, `col_reads`,
`row_calls` and `col_calls` in the log. Read counts include prefetch, while
calls exclude subsequent positions served from a shared result.

The [0035 channel experiments](../docs/benchmark/inference-sets/records/0035-cpu-hybrid/README.md)
also have an opt-in [mixed expert decoder](src/host/qwen4/channel/guided.rs).
Use the [0036 preparation commands](../docs/benchmark/inference-sets/records/0036-cpu-guided/README.md)
to build a separate cache from trusted BF16 weights and a Q8 calibration trace.
Reserve about 31 GiB of free disk. Keep the original Q8 cache for the rest of
the model. Set both variables below in a fresh PowerShell session.

```powershell
$env:AIOS_CPU_MIXED_DIR='output/cpu-0036/mixed'
$env:AIOS_CPU_CHANNEL_MODE='guided'
$env:AIOS_CPU_AUTO='1'
node tools/qwen4-cpu.cjs 'How does a CPU cache work?' 128 88
```

The approximate path requires row layout. Leave `AIOS_CPU_DOWN_COLUMNS`
and `AIOS_CPU_LAYOUT_AUTO` unset. Each backbone routed expert keeps 320
channels in Q8 and 128 in Q4. Its 32-dimensional guide picks Q8 or Q4 for
the remaining 64 channels at each position. Both copies are read on a miss.
Use `fixed` to force these 64 channels to Q8. Check `channel_mode` and the
per-request `switch_q8` and `switch_q4` counts including prefill and rejected
draft positions. The token proposal guide and MTP are independent of this
channel guide. Unset both mixed expert variables to restore full Q8.

The [0037 experiment](../docs/benchmark/inference-sets/records/0037-cpu-waves/README.md)
adds an opt-in batch path and a separate residual cache. Follow its conversion
instructions once using the 0036 files. A new cache uses about 28.4 GiB.
Keep the original Q8 weights for sensitive layers. From a fresh shell,
after building the current example, run the same set with and without
the residual directory.

```powershell
$env:AIOS_CPU_WAVE='4'
$env:AIOS_CPU_HEADER='1'
$env:AIOS_Q4_THREADS='8'
$set='docs/benchmark/inference-sets/0037-wave37.tsv'
node tools/qwen4-cpu.cjs "--set=$set" 64 88
$env:AIOS_CPU_RESIDUAL_DIR='output/cpu-0037/residual'
node tools/qwen4-cpu.cjs "--set=$set" 64 88
```

Use 1, 2, 4 or 8 independent requests per wave and at least 8 expert slots.
All requests in a wave start together. They share a worker pool, model,
expert cache and batched projections. Each request has its own causal
state and stops independently. The next wave waits for all current requests.
The offline runner defaults to greedy decoding with FP32 KV and speculation disabled.
Its first-token and per-round timestamps are measured inside the engine.
The runner emits the answers after each wave. Unset `AIOS_CPU_WAVE` to
return to normal single-stream decoding. Unset `AIOS_CPU_RESIDUAL_DIR`
to disable the approximate layer policy. The residual mode is incompatible
with column layouts and the older dual-copy channel cache.

To isolate FFN and vocabulary weight sharing in waves, set
`AIOS_CPU_HEADER=0` and choose `AIOS_CPU_WEIGHT_SHARE` as follows.

| Value | FFN matrices across requests | Output vocabulary |
| --- | --- | --- |
| `off` | Separate projections | Separate projections |
| `ffn` | Reuse Gate, Up and Down for common routed experts and the dense shared expert | Separate projections |
| `all` (default) | Same as `ffn` | Batched projection |

The process still owns one model and an expert cache. These switches keep
attention batching and the independent KV states unchanged. Each request
uses its own activation vector, including when the quantized weight row
is unpacked once for multiple requests. Check `prefix=0` and `weights` at
startup. Per-wave `decode_shared`, `dense_reuse` and `head_reuse` count
additional input positions served by grouped routed experts, dense FFNs
and output projections during decode. See the
[weight-sharing experiment](../docs/benchmark/inference-sets/records/0038-cpu-weight-share/README.md).

For [experimental joint verification](../docs/benchmark/inference-sets/records/0039-cpu-joint/README.md),
use the wave settings above with the prepared MTP cache and the residual directory.

```powershell
$env:AIOS_CPU_HEADER='0'
$env:AIOS_CPU_WEIGHT_SHARE='all'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_CPU_JOINT='1'
node tools/qwen4-cpu.cjs "--set=$set" 64 88
```

Each active stream can submit one proposal. The target verifies all rows
in a shared batch while keeping each stream's rollback state separate.
The scheduler groups rows by expert, shares channel and output tiles, and
starts correction reads when the guide requests them. Without the residual
directory it runs Q8 experts without corrections. Joint timing tuples give
elapsed milliseconds, active requests, proposals and accepted proposals.
Only confirmed outputs count toward throughput. Clear `AIOS_CPU_JOINT`
to restore ordinary waves. Clear `AIOS_Q4_MTP` to disable MTP when
returning to the single-stream decoder.

For the [0040 CPU experiments](../docs/benchmark/inference-sets/records/0040-cpu-chain/README.md),
keep joint verification enabled with the residual directory. Both settings
are opt-in. Set them independently to reproduce the ablations.

```powershell
$env:AIOS_CPU_CORRECTION_CACHE='1'
$env:AIOS_CPU_WAVE_DEPTH='4'
node tools/qwen4-cpu.cjs "--set=$set" 64 88
```

The correction cache keeps one lazily populated slot per guided layer and
expert for the lifetime of the model. With 20 guided layers its payload
is bounded by 1080 MiB, plus page alignment and metadata. Expert eviction
leaves these slots intact. Target workers compute the Q8 core before
waiting for corrections. The per-wave `diff_wait_ns` counter sums worker
times at unresolved slots, so overlapping waits can exceed elapsed time.
With the cache off, corrections follow the base expert's lifetime.

Wave depth defaults to 1. Values 2 through 4 allow each stream to extend
its proposal using confidence and conditional acceptance history. At most
16 rows are verified together. Primary requests have priority. Only a
contiguous matching prefix is committed. The counters `proposed` and
`kept` list the four proposal positions in order, including rejected
suffixes in the first counter.

On GGUF, set the same flag before constructing a GenericModel and call
`generate_guided` with a matching guide. It compares plain decoding, one
proposal and adaptive chains up to seven. Use `guide_schedule()` to read the
completed rounds, switches and retained depth cap. Check `guide_restored()`
for a history hit. See the [initial scheduler](../docs/benchmark/inference-sets/records/0030-cpu-scheduler/README.md)
and [restart comparison](../docs/benchmark/inference-sets/records/0031-cpu-reuse/README.md).

## Default model and limits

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

## Windows CPU Setup

**纯 CPU 配置与复测** · [查看成绩与机器配置](../README.md#windows-cpu-benchmarks)

测试平台为 Windows 11 x64、Ryzen 9 8945HX（16 核 32 线程）、32 GB 内存。下文在仓库根目录用新开的 PowerShell 运行，需要 Rust、Cargo、Node.js、本地模型和可用的离线依赖。不同模型串行测试。不要在进程启动后才修改开关。

### 1. 构建和选择入口

下面用独立目录构建当前源码，不覆盖存档程序。复核历史结果时，先用 `Get-FileHash` 比对各报告的程序摘要。重建版本与历史散列不同时，应单列结果。历史脚本包含归档路径，复跑时保留原始日志。

```powershell
$env:RUSTFLAGS = '-C target-cpu=native'
cargo build --manifest-path aios-inference/Cargo.toml --locked --offline --release --features host --example guide --example qwen4 --target-dir output/readme-cpu
if ($LASTEXITCODE) { throw 'CPU build failed' }
$bin = 'output/readme-cpu/release/examples'
$guide = "$bin/guide.exe"
$qwen4 = "$bin/qwen4.exe"
$sets = 'docs/benchmark/inference-sets'
Get-FileHash $guide,$qwen4
```

| 目标 | 调用入口 | 需要的权重 |
|---|---|---|
| Qwen3 通用推理 | [guide](examples/guide.rs) 的 `bench` 或 `resident` | `models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf`、`models/Qwen3-0.6B-Q4_K_M.gguf` |
| Qwen3-4B 专用实验 | [0025 的 paired_cpu](../tools/cpu-tiles/README.md) | 4B GGUF 和匹配的逐层选核表。按实验目录说明准备 0024 依赖 |
| Qwen4-35B-A3B | [qwen4-cpu.cjs](../tools/qwen4-cpu.cjs) 调用 `qwen4.exe waves` | `models/qwen4-parts` 原始分片和分词文件、Stripe16 Q4 主模型与 MTP 缓存 |

### 2. Qwen3 通用引擎 V3

复测 [0056](../docs/benchmark/inference-sets/records/0056-v3-replay/README.md) 时，`bench` 的位置参数依次为主模型、分词后的输入、每题输出上限、线程数、可选草稿模型。下列输入文件已是 token ID，不能直接替换成包含题面的七列 TSV。

```powershell
$m4 = 'models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf'
$m06 = 'models/Qwen3-0.6B-Q4_K_M.gguf'
$original = 'docs/benchmark/records/qwen3-small-20261219/prompts-0045.tsv'
$fresh = "$sets/records/0056-v3-replay/prompts.tsv"
$env:AIOS_CPU_TILE_MODE = 'matrix'
$env:AIOS_DRAFT_MAX = '3'
$env:AIOS_PINNED = '1'
& $guide bench $m4 $original 64 8 $m06
& $guide bench $m4 $fresh 64 8 $m06
& $guide bench $m4 $original 64 12
& $guide bench $m06 $original 64 8
```

- `matrix` 允许支持的 VNNI 内核按矩阵选择分块。`AIOS_PINNED` 沿用原始命令，不能据此判断 CPU 绑核或权重锁页。`AIOS_DRAFT_MAX` 控制 `bench` 的草稿长度。
- 读取 `greedy`、`spec`、`draft_verified`、`concurrent_8way` 四行；未传草稿模型时没有第三行。计时包含提示处理。程序对照本轮贪心输出逐题断言，先检查退出码。原题 4B 单路草稿和 8 路批量复测分别为 23.51、85.14 token/s。
- [0054 常驻测试](../docs/benchmark/inference-sets/records/0054-gguf-resident/run.cjs) 使用 `guide resident`。设置 `AIOS_GGUF_PRELOAD=1` 预读有效的映射权重，设为 `0` 做按需映射对照。每行 1、2、4 或 8 条请求，按竖线分隔。单路带草稿时固定最多 3 步，批量走目标模型。重复题和[首次新题](../docs/benchmark/inference-sets/records/0055-gguf-fresh/README.md)分开统计。

### 3. Qwen4 全 Q4 缓存准备

本机使用 AVX-512 VNNI。保留原始 33 个分片供查表和非量化参数使用。已有两个 `complete` 标记以 `q4s16:` 开头时跳过本步。首次准备需要约 19 GiB 额外空间。下面只在两个目标目录均不存在时创建新缓存，重排会就地修改新生成的权重。若已有其他格式或未完成目录，请先核实来源。

```powershell
$source = 'models/qwen4-parts'
$mainCache = 'output/qwen4-q4-v1'
$mtpCache = 'output/qwen4-mtp-q4-v1'
if (!(Test-Path $mainCache) -and !(Test-Path $mtpCache)) {
    foreach ($part in 'main','mtp') {
        $dest = if ($part -eq 'main') { $mainCache } else { $mtpCache }
        $steps = if ($part -eq 'main') { 'pack-q4','repack-q4-16' } else { 'pack-mtp-q4','repack-mtp-q4-16' }
        foreach ($step in $steps) {
            & $qwen4 $step $source $dest
            if ($LASTEXITCODE) { throw "Failed at $step" }
        }
    }
}
foreach ($dest in $mainCache,$mtpCache) {
    if ((Get-Content "$dest/complete" -Raw -ErrorAction Stop) -notmatch '^q4s16:') { throw "Check $dest" }
}
```

### 4. Qwen4 并发、预填充与驻留

复测 [0053 的 16 token 短题](../docs/benchmark/inference-sets/records/0053-resident/README.md)。每档启动一个进程，三轮共用模型。使用同一 PowerShell 中的 `$qwen4` 和 `$sets`。末尾的 256 是每层专家槽位上限，题集内的 `limit` 决定输出长度。

```powershell
$env:AIOS_QWEN4_EXE = $qwen4
$env:AIOS_CPU_WEIGHTS = 'q4'
$env:AIOS_CPU_JOINT = '1'
$env:AIOS_Q4_MTP = 'output/qwen4-mtp-q4-v1'
$env:AIOS_Q4_MMAP = '1'
$env:AIOS_CPU_HEADER = '0'
$env:AIOS_QWEN4_PREFILL = 'chunked'
$env:AIOS_Q4_PRELOAD = 'q4'
$env:AIOS_Q4_PASSES = '3'
$set = "$sets/records/0053-resident/short.tsv"
foreach ($w in 2,4,8,1) {
    $env:AIOS_CPU_WAVE = "$w"
    $env:AIOS_Q4_THREADS = if ($w -eq 8) { '16' } elseif ($w -eq 4) { '12' } else { '8' }
    $env:AIOS_Q4_SAMPLE_WAVES = "$(32 / $w)"
    node tools/qwen4-cpu.cjs "--set=$set" 16 256
    if ($LASTEXITCODE) { throw "Failed at width $w" }
}
```

| 想验证的项目 | 设置和读数 |
|---|---|
| 预读是否生效 | `AIOS_Q4_MMAP=1` 映射专家，`AIOS_Q4_PRELOAD=q4` 预读核心和 MTP。用 `AIOS_Q4_PRELOAD=off` 关闭预读。查看 `resident_pid`、`valid_pages / pages`。mmap 下 `misses=0` 无法证明物理内存全命中 |
| 分块与逐位置 | `AIOS_QWEN4_PREFILL=chunked` 为默认，`0045` 仅切回旧预填充逻辑。复测 [0050](../docs/benchmark/inference-sets/records/0050-accept/run.ps1) 时关闭预读、设 `AIOS_Q4_PASSES=1`，换用 `0050-accept50.tsv`，长回答另用 `records/0050-accept/long.tsv`。历史程序需单独获取 |
| 固定模板复用 | `AIOS_CPU_HEADER=1` 复用 16 个固定模板 token。[0046](../docs/benchmark/inference-sets/records/0046-cache/README.md) 的首字改善与权重预读分开测量 |
| 计算吞吐 | 0053 丢弃前 32 个请求。剩余两轮汇总所有波次，解码用 `sum(decoded) / sum(last - first)`，全程用 `sum(output) / sum(last)`。每轮 32 条请求先取首字 P50，再平均两轮。参见[统计代码](../docs/benchmark/inference-sets/records/0053-resident/check.cjs) |

## Windows CPU 常驻与自动预读

两个交互脚本默认使用 output/resident-auto 下的新构建。切换版本时检查 AIOS_GUIDE_EXE 和 AIOS_QWEN4_EXE。每次启动加载一个目标模型及配置指定的草稿，保持进程直到退出或标准输入关闭。模型路径由调用方指定。预读只影响映射文件，不能限制模型重排、KV 或其他进程的内存占用。

- 默认 auto 根据加载后尚需预读的映射字节数判定。GGUF 合计目标与草稿。35B 的联合 Stripe16 Q4 mmap 路径包含专家、MTP 和词嵌入，巨型 N-gram 表始终按需。Q8、混合残差和关闭 mmap 的路径跳过自动预读。
- Windows 可用物理内存至少覆盖剩余映射、4 GiB 余量和 512 MiB 启动缓冲时开始。AIOS_CPU_RESERVE_MIB 可提高余量。最多每读 64 MiB 重新检查，余量不足或探测失败即暂停。恢复需要再次满足启动缓冲，每次请求或批次前最多续读 4 MiB。该开销在引擎内部的请求计时之外。读完一遍即停止，不锁页、不反复重读、不自动退出进程。
- 日志 preload_policy=warm 表示开始或恢复，demand 表示按需，preload_complete 表示完成一次遍历。参数为保守初值，见[功能验证](../docs/benchmark/records/auto-resident/README.md)。

## 35B 全 Q4 单进程交互

从仓库根目录在 Windows PowerShell 运行。需要已打包的 Stripe16 Q4 主模型、MTP 和本地模型原始查表分片。

```powershell
$env:RUSTFLAGS='-C target-cpu=native'
cargo build --offline --locked --release --features host --manifest-path aios-inference/Cargo.toml --example qwen4 --target-dir output/resident-auto
node tools/qwen4-resident.cjs 128
```

同一进程逐行读取独立问题，输入 /exit 或关闭标准输入后退出。第二个参数优先于 AIOS_Q4_PRELOAD，可选 auto（默认）、off、q4 或 full。q4 强制预读主模型、专家和 MTP 的推理权重，保留原始 BF16 N-gram 表按需查行。预读不锁页。首个参数是每题生成上限，提示加输出至多 2048 token。该入口固定单路 8 线程、联合解码、分块预填充，关闭公共模板。保留模型和线程池，每题新建上下文。

仅在内存充足的主机考虑 full 模式，另映射并预读所有 N-gram 表。当前权重至少需要 57 GiB，另需系统和运行内存。本机 32 GB 不足，full 会报错退出。只验证了容量不足分支。自动模式默认关闭页采样。手动 q4/full 模式下 AIOS_Q4_SAMPLE_WAVES 默认为 32，按波次记录进程 ID 与 Windows 工作集中的权重页数，0 仅在预读后采样。采样是瞬时观察，不能保证后续常驻。常规批测可在 waves 模式设置 AIOS_Q4_PASSES，将同一批输入按次序送往同一进程，只有输入耗尽后才关闭。

[0052 预读与同进程对照](../docs/benchmark/inference-sets/records/0052-resident/README.md)

### 35B 全 Q4 可选 CUDA 输出层

默认走纯 CPU。实验开关 `AIOS_Q4_GPU_HEAD=1` 在进程启动时把主模型的 Q4 词表输出层复制到 NVIDIA GPU，权重约 273 MiB，另需 CUDA 上下文和工作区。CPU 仍保留这份权重，负责注意力、专家、MTP 草稿、激活量化和最终选词。每个预测位置从 GPU 回传 248320 个 FP32 分数。实际收益见 [0059 同题对照](../docs/benchmark/inference-sets/records/0059-q4-head/README.md)。

使用上节的原生构建和模型。需要 AVX-512 VNNI、Stripe16 Q4、联合解码、全量权重共享及支持随附 PTX 9.0 的 NVIDIA 驱动。以下命令用固定 8 线程，禁用预读，结束时输入 `/exit`。

```powershell
$env:AIOS_Q4_GPU_HEAD='1'
try {
    node tools/qwen4-resident.cjs 128 off
} finally {
    Remove-Item Env:AIOS_Q4_GPU_HEAD -ErrorAction SilentlyContinue
}
```

启动时检查 `cuda_head_bytes=286064640`，退出时看 `cuda_head_calls` 和 `positions`。设为 `verify` 会在 CPU 重算主模型输出层，逐位核对全部词表分数，仅用于诊断。设为 `0`、`off` 或清除变量后重启可回到 CPU。显式启用时若设备初始化失败会报错。该开关用于 35B 的 `waves` 入口，包括上述常驻脚本，未覆盖 Q8 或小模型。

## Qwen3 4B 与 0.6B 常驻推理

在仓库根目录构建一次。两条启动命令任选一条，打开新的终端可以独立运行另一模型。

```powershell
$env:RUSTFLAGS='-C target-cpu=native'
cargo build --manifest-path aios-inference/Cargo.toml --offline --locked --release --features host --example guide --target-dir output/resident-auto
node tools/qwen3-resident.cjs 4B 128
node tools/qwen3-resident.cjs 0.6B 128
```

每行一个独立问题，输入 /pages 采样工作集，/exit 或关闭标准输入释放模型。128 为最多生成的 token 数。此入口按固定输出预算计算，显示时截到首个结束标记。仅用于单用户本地输入。各题的 KV 独立，复用固定模板头、模型、线程池和在线预测库。输出使用仓库 cpu-tiles 的 GGUF 分词规则。需要 models 下对应的两个 Q4_K_M 文件，启动时核对词表。

- 4B 使用 GenericModel 与 0.6B 验证草稿，最大草稿 3。0.6B 独立运行使用单模型推测。CPU 均为 8 线程，FP16 KV，matrix 选核。没有改变 0025-A 的专有路径。
- 底层 guide resident MODEL MAX_NEW THREADS [DRAFT] 从标准输入逐行读取已套 Qwen3 模板的 token ID，空白分隔。批量行用 | 分隔 2–8 个请求，批量走 generate_batch_concurrent，不做小模型草稿。空行检查驻留。只传入受信的本地 Qwen3 GGUF 和匹配词表。
- AIOS_GGUF_PRELOAD 默认 auto，1 强制预读，0 或 off 关闭预读。Windows 工作集计数使用重排后的有效矩阵、词嵌入、归一化参数等实际使用的页，不重复计入重排前的文件页。不会锁页。无模型的全局后台服务。

[0054 并发与预读](../docs/benchmark/inference-sets/records/0054-gguf-resident/README.md) · [0055 独立新题](../docs/benchmark/inference-sets/records/0055-gguf-fresh/README.md)
