# R0 CPU Reference Backend Design

Status: proposed for review, 2026-12-03. The small Transformer route is the working assumption after an optional route question remained unanswered. No R0 implementation is accepted yet.

## Objective and scope

Build a pure-Rust user-mode CPU reference backend in an isolated R0 stage derived from the accepted AIOS guest. It must tokenize input, load a bounded small model from immutable guest-visible bytes, compute logits, select a token deterministically, and return errors for malformed weights and out-of-range inputs. An independent reference implementation checks outputs. This is the correctness foundation for R1 concurrent inference and R2 real Gemma/Qwen3-ASR adapters; a tiny fixed model is not itself ASR or a claim of those model families' compatibility.

## Alternatives considered

1. **Small Transformer first (selected working assumption).** A one-layer causal decoder with explicit fixed dimensions exercises embedding lookup, normalization, linear algebra, attention, nonlinearity and output projection. An intentionally simple tokenizer and versioned model container make numerical and boundary behavior independently checkable before external format adapters.
2. **Load existing model format first.** This brings real weights earlier but couples the first correctness gate to a much larger architecture, tokenizer and licensing/format investigation. No compatible local weight asset has been verified in the workspace.

The design keeps model parsing separate from tensor operations and tokenizer behavior so R2 can add format and architecture adapters without changing task permissions.

## Model and numerical contract

Use a scalar `f32` reference path with explicitly documented operation order. The fixture model is one causal decoder layer, vocabulary 16, context 8 tokens, hidden width 8, two attention heads, head width 4, feed-forward width 16. Layers: token embedding, RMSNorm, causal Q/K/V attention with stable softmax, output projection and residual, RMSNorm, SwiGLU feed-forward and residual, final RMSNorm and vocabulary projection. Positional handling is RoPE with fixed frequencies stored in the fixture; all dimensions and offsets are checked before multiplication or allocation. Greedy token choice breaks ties by the lowest token ID. These choices exercise the operators needed for later adapters while keeping the guest fixture within its present memory budget.

The R0 tokenizer is a versioned UTF-8 byte-token table for the 16 fixture symbols, with explicit BOS/EOS and unknown-token rejection. It is a test tokenizer, not a substitute for Gemma or Qwen tokenizers. The immutable model container carries magic, version, dimension fields, tensor count, ordered tensor descriptors, byte lengths, finite-value constraints and SHA-256 of the payload. The loader rejects truncation, overlap, overflow, NaN/Inf weights, duplicate/missing tensors, excess dimensions and hash mismatch before inference. Record the complete container SHA-256, tokenizer table SHA-256 and exact fixture input bytes.

The independent reference is a separately written scalar Python script using only its standard library and the documented container specification. It must not import or call the Rust operators. For fixed inputs compare each output logit to the reference with `abs(a-b) <= 1e-4 + 1e-4*abs(b)` and require exact token IDs. Record the reference script hash, model hash, vectors and raw outputs. Boundary vectors cover empty input, maximum context, unknown UTF-8/token, tensor shape mismatch, overflowed offsets, truncation, corruption and non-finite values.

## Guest isolation and floating-point state

The model bytes ship in a dedicated, read-only guest boot asset and are mapped or copied into the R0 ring-3 worker through a bounded loader interface. The worker has no arbitrary host file path or device I/O. The test VM uses only fresh file-backed virtual disks. Later R1 may replace the boot asset with a shared signed package model store; R0's loader API must not assume a host pathname.

Current `Context` saves only general-purpose registers and the interrupt frame. Before concurrent `f32` inference is accepted, add a per-task 16-byte-aligned 512-byte FXSAVE area (or a CPUID-validated equivalent), enable the required x86 control bits, initialize each task's state, save before a switch and restore for the next task. Test two preempted ring-3 tasks with distinct XMM and rounding states; terminate one and prove the other's state and output remain unchanged. Unsupported CPU features fail closed. Keep SIMD optimization out of R0; the save/restore is for correctness and isolation, not a speed claim.

## Integration and acceptance

The R0 worker is a separate user-mode service/test program, not kernel inference. Its interface accepts bounded token IDs and a model handle, returns logits/token or a typed error, and does not submit tasks or grant capabilities. Host tests run the same Rust core with fixture vectors. QEMU and a dedicated VMware guest must boot an identical hashed R0 image, execute normal and malformed vectors in ring 3, and print only token/logit summaries, errors and hashes to serial. No raw private prompt or model bytes are logged. Audit boot/service disk hashes and changed service LBAs; no physical disk passthrough and no changes to existing VMs. Preserve first failures and rerun the failing and related cases after fixes.

R0 is PASS only after independent numerical comparison, tokenizer/loader negative cases, floating-point context isolation, QEMU and VMware guest evidence all pass with source, build, image, script and model hashes. R1 and R2 remain NOT RUN until their own gates. M3.3 full voice acceptance remains open until R2 and the deferred microphone removal/recovery gate are resolved.
