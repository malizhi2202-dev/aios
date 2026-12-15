# R0 CPU Reference Backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. The current agent executes sequentially; no subagent is required.

**Goal:** Run a numerically checked small Transformer in an isolated AIOS ring-3 guest process with a bounded model loader and per-task floating-point state isolation.

**Architecture:** Copy the accepted M3.3 source into `R0-CPU-REFERENCE` without `target` or `dist`; preserve M3.3 evidence. Keep tensor/tokenizer/model parsing in a no_std library shared by host tests and a separate guest user ELF. Supply immutable model bytes through a bounded guest boot asset, add per-task FXSAVE state before using f32 in preempted guest processes, and compare guest summaries with an independent Python reference.

**Tech Stack:** Rust 1.85/no_std x86-64 UEFI, scalar f32, Python standard library reference, QEMU/OVMF and dedicated VMware file-backed VM.

**Spec:** `../specs/2026-12-03-r0-cpu-reference-design.md`

## Global Constraints

- R0 implementation stays in `D:\ai\aios\R0-CPU-REFERENCE`; M33 source, images and accepted logs stay untouched.
- Inference runs in ring 3; kernel only validates and transfers bounded model bytes, saves CPU state and enforces permissions.
- No Ollama, network model download, host filesystem path inside guest, physical disk passthrough or change to existing VM.
- Store first failing and final host/guest logs, source/model/reference/image SHA-256, environment, changed service LBAs and coverage boundary.
- R0 is not ASR; M3.3 full voice, R1/R2 and deferred microphone source removal remain open.

## File structure

- `R0-CPU-REFERENCE/src/inference/{mod.rs,model.rs,tokenizer.rs,tensor.rs,decoder.rs}`: bounded model representation, tokenization, scalar operators and one-layer inference.
- `R0-CPU-REFERENCE/user/inference.rs`: separate ring-3 guest worker and serial summary.
- `R0-CPU-REFERENCE/src/arch/{ring.rs,ring.S}`: immutable asset transfer and per-task floating-point state.
- `R0-CPU-REFERENCE/tests/inference_{model,tokenizer,tensor,decoder}.rs`: host correctness and negative cases.
- `R0-CPU-REFERENCE/reference/r0_reference.py` and `reference/fixture_model.bin`: independent implementation and deterministic model.
- `R0-CPU-REFERENCE/scripts/test-r0-{qemu,vmware}.*` and `dist/R0-ACCEPTANCE.md`: isolated guest harnesses and evidence.

## Review focus

- Truncated/overlapping model tensors: model parser rejects before exposing any tensor; Task 2 tests each case.
- Non-finite weights or softmax overflow: loader/inference reject or normalize stably; Tasks 2 and 4 test it.
- Unknown UTF-8 fixture token and overlong context: tokenizer rejects without truncation; Task 3 tests it.
- Timer preemption between two f32 tasks: FPU state is owner-isolated; Task 1 guest test compares per-task XMM/rounding sentinels.
- Malformed user pointer or excess asset read: supervisor returns an error without copying; Task 5 tests it.

## Tasks

### Task 0: Isolated stage and red test harness

**Interfaces:** stage `R0-CPU-REFERENCE` uses the M33 Rust crate and build scripts, with fresh `dist`/`target` only.

- [x] Copy M33 source/config/scripts/user/tests into the new stage, excluding generated artifacts and VM files. Record source tree manifest; never modify the M33 stage.
- [x] Run `cargo test --offline --locked --features task-workspace-test,m33-workbench` in R0 and record baseline exit/log/hash.
- [x] Add `tests/inference_model.rs` requiring `Model::parse(&[u8]) -> Result<Model<'_>, ModelError>`; run the focused test and record expected red failure.
- [x] Write the Task 0 checkpoint row with source/baseline/red evidence and exact Task 1 next action.

### Task 1: Floating-point context isolation

**Files:** `src/arch/ring.rs`, `src/arch/ring.S`, `tests/fpu_context.rs`, guest test harness.

**Interfaces:** `FpuState` is 16-byte aligned, 512 bytes per task; task initialization, save, restore and teardown are explicit.

- [x] Add a failing host layout/CPUID policy test and a red QEMU guest test with two preempted ring-3 tasks holding different XMM and MXCSR values.
- [x] Implement CPUID-gated FXSAVE/FXRSTOR, required CR0/CR4 setup and per-task initialized state. Restore before returning to a different ring-3 task; deny unsupported CPU.
- [x] Rerun red test in QEMU; terminate A and verify B retains its value. Run M33 scheduler/permission regressions and record serial/image hashes.
- [x] Record failure, fix, regression, remaining VMware verification and Task 2 next action in checkpoint.

### Task 2: Bounded model container

**Files:** `src/inference/model.rs`, `tests/inference_model.rs`, fixture generator/reference files.

**Interfaces:** `Model::parse(bytes: &[u8]) -> Result<Model<'_>, ModelError>` returns checked tensor views; `Model::tensor(kind: TensorKind) -> Result<TensorView<'_>, ModelError>` never reads outside the input. Ruling: a borrowed `&[f32]` from arbitrary model bytes could be unaligned, so `TensorView::get` decodes checked little-endian values.

- [x] Write red tests for exact fixture dimensions, truncation, offset/length overflow, overlap, duplicates, missing tensor, hash mismatch and NaN/Inf.
- [x] Implement versioned parser with checked arithmetic and payload SHA-256; generate fixed model bytes and record its hash.
- [x] Run focused parser tests and full offline locked suite; record both logs and hashes.
- [x] Update checkpoint and proceed to Task 3.

### Task 3: Fixture tokenizer

**Files:** `src/inference/tokenizer.rs`, `tests/inference_tokenizer.rs`.

**Interfaces:** `Tokenizer::parse(bytes: &[u8]) -> Result<Self, TokenError>` and `Tokenizer::encode(&self, text: &str, out: &mut [u16]) -> Result<usize, TokenError>`.

- [x] Write red tests for BOS/EOS, known ASCII/UTF-8 fixture tokens, unknown token, invalid UTF-8 table, empty input and 8-token context overflow.
- [x] Implement bounded exact token mapping with no silent truncation; record table SHA-256.
- [x] Run focused and full offline locked tests, then checkpoint.

### Task 4: Scalar Transformer and independent reference

**Files:** `src/inference/{tensor.rs,decoder.rs}`, `tests/inference_{tensor,decoder}.rs`, `reference/r0_reference.py`.

**Interfaces:** `Decoder::logits(model: &Model<'_>, tokens: &[u16], out: &mut [f32; 16]) -> Result<(), InferError>`; `Decoder::next_token(...) -> Result<u16, InferError>` uses lowest-ID tie break.

- [x] Write red operator tests for matmul, RMSNorm, RoPE, causal attention/stable softmax, SwiGLU, finite outputs and shape/context errors.
- [x] Implement scalar f32 operators and one-layer decoder in Rust, keeping kernel free of model operations.
- [x] Independently implement the documented math in Python standard library; compare per-logit using `1e-4 + 1e-4*abs(reference)` and exact token IDs over fixed vectors. Preserve raw results and hashes.
- [x] Run full host regressions and checkpoint numerical scope, failures and Task 5.

### Task 5: Guest asset and ring-3 inference

**Files:** `user/inference.rs`, `src/arch/ring.rs`, boot asset builder, `tests/inference_guest.rs`, QEMU harness.

**Interfaces:** a bounded read-only guest asset call returns only model/tokenizer bytes to the authorized inference worker; malformed pointers/lengths return errors.

- [x] Write red host authorization/oversize tests and a red QEMU guest vector test; malformed pointer rejection is exercised in the guest.
- [x] Add the immutable boot asset, bounded copy, worker ELF and serial summary. Verify model SHA-256 in guest before inference.
- [x] Run QEMU normal and malformed vectors with the same hashed image, independently compare logits/tokens, audit disk writes and preserve red/green logs.
- [x] Run related Workbench/task/approval regression and checkpoint.

### Task 6: VMware and integrated R0 acceptance

**Files:** `scripts/test-r0-vmware.ps1`, `dist/R0-ACCEPTANCE.md`, `AIOS-CHECKPOINT.md`, `AIOS-TESTING.md`.

- [x] Boot isolated dedicated R0 VMware VMs from file-backed images; preserve the Ubuntu and M33 VM inventory.
- [x] Exercise normal, malformed, FPU context-isolation and token vectors; compare guest output with independent reference and record tool versions, command/exit, image/model/script/serial hashes.
- [x] Audit boot/service disks and changed service LBAs; investigate and rerun failures without weakening assertions.
- [x] Review every R0 requirement against host/QEMU/VMware evidence; record the scoped R0 acceptance and advance to R1 planning. Keep M3.3 voice and microphone removal state unchanged until their own gates pass.
