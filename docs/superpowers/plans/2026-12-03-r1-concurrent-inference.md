# R1 Concurrent Inference Service Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run one workspace-authorized inference service in the AIOS guest for eight actual client tasks, with bounded streaming, cancellation, incremental KV state, fairness and measured performance.

**Architecture:** Derive an isolated R1 stage from accepted M15. First extend guest task/IPC capacity to nine live identities and sixteen endpoints; then implement the fixed-model R0 decoder as a shared ring-3 service using M1.5 IPC. Keep numerical correctness, functional concurrency and performance as separate gates.

**Tech Stack:** Rust `no_std`, x86_64 UEFI and ring-3 ELF, PowerShell, Python standard library, QEMU TCG, VMware Workstation 17.6.2.

**Spec:** `../specs/2026-12-03-r1-concurrent-inference-design.md`

## Global Constraints

- Work in a new `D:\ai\aios\R1-CONCURRENT-INFERENCE` stage copied from accepted `M15-IPC-SERVICE`; do not change accepted R0/M15/M33 stages, existing Ubuntu/M33 VMs or physical disks. No scheduled timer.
- Eight **actual** client ring-3 tasks plus one shared ring-3 server must be live together. Extend task directory to nine slots and IPC to sixteen endpoints/nine participating identities in this R1 stage only. Keep the M1.5 256-byte message cap and four-message endpoint queue.
- Request: versioned little-endian frame, request ID, R0 model handle, at most eight input tokens, one to four output tokens, response handle. Reject `prompt_len + max_new_tokens > 8` at admission; no sliding or truncation.
- Per client: at most one active plus two waiting requests, in arrival order; 512 bytes of KV for its active request only. Global active-plus-prefix KV cap 4096 bytes, with at most one 512-byte prefix entry per workspace. Cache key includes model hash, workspace and exact prefix; cross-workspace hits are forbidden. Client exit drops frames/cache without claiming terminal delivery.
- Server prefill at most two positions per client per round, decode one output token per active client per round, reserve one slot for oldest short request, and close batch after two scheduler ticks or eight eligible clients. Refine only after preserving failed evidence.
- Baseline and R1 must use the same model, `f32` precision, 1-vCPU guest allocation and prompt/output mix. Warm up and run at least five trials for 1/2/4/8 clients. Preserve raw CSV, source/model/ELF/EFI/root/script/serial hashes, tool versions, disk LBA deltas and VM inventory in atomic checkpoints. Unrun gates remain NOT RUN.
- Use red tests before new implementation. Every independently testable task ends with an evidence report and atomic checkpoint row. No commit command is possible until this workspace has a Git repository; record hashes instead.

## File Structure

- `src/task_workspace.rs`, `src/task_coordinator.rs`, `Cargo.toml`: R1 nine-task directory/coordinator and feature declaration, preserving M15 defaults.
- `src/ipc_service.rs`: R1-configured sixteen endpoint/nine identity caps while keeping M1.5 defaults and grant/generation semantics.
- `src/arch/ring.rs`, new `src/arch/r1_scheduler.rs`: retain M1 bootstrap; feature-gated nine-context scheduler, ring-3 task lifecycle, IPC grants and FPU state save/restore.
- `src/inference/stream_protocol.rs`: checked wire records, stable error/status codes and bounded encoding/decoding.
- `src/inference/incremental.rs`: fixed R0 model incremental prefill/decode with explicit KV state and numerical order.
- `src/inference/stream_server.rs`: per-client admission queues, response retention, cancellation, cache accounting, fairness and tick timestamps; no kernel inference.
- `src/inference/prefix_cache.rs`: bounded workspace-keyed prefix KV reuse, eviction and reset within the global 4096-byte budget.
- `user/r1-server.rs`, `user/r1-client.rs`: separate no-std ring-3 ELFs; `scripts/build-user-rust.ps1` and `scripts/build-task-bundle.ps1` select only the R1 feature path.
- `reference/r1_stream_reference.py`, `reference/r1_expected.json`: independent token/logit reference, not importing Rust operators.
- `tests/r1_capacity.rs`, `tests/r1_protocol.rs`, `tests/r1_incremental.rs`, `tests/r1_stream_server.rs`: host red/green boundary and simulated-clock checks.
- `scripts/test-r1-qemu.py`, `scripts/test-r1-vmware.ps1`, `scripts/verify-r1-serial.py`, `scripts/bench-r1.py`, `scripts/test-bench-r1.py`: fresh file-backed guest matrices, independent verifier, raw benchmark CSV and parser tests.
- `dist/R1-ACCEPTANCE.md`: requirement-to-evidence review and explicit correctness/performance boundaries.

## Review Focus

- A ninth live identity must fail before the R1 capacity extension and succeed afterward without changing accepted M15 artifacts; Task 1/2 tests.
- A guessed response handle or forged task/workspace fields must never route another client's token; Task 3/5/7 tests.
- A full response endpoint must hold at most one pending frame and must not stall another client; Task 5/7 tests.
- Cancellation during prefill or decode must free exactly that request's KV bytes and emit no later token; Task 5/7 tests.
- A short request arriving behind a long prefill must receive a bounded opportunity, even with eight active clients; Task 5/7/9 tests.
- The same token prefix from another workspace must miss the private cache; Task 5/7/9 tests.

---

### Task 0: Isolated stage and accepted baseline

**Files:** Create `R1-CONCURRENT-INFERENCE` source copy, `dist/R1-BASELINE-SOURCE.sha256`, `dist/R1-TASK0.md`; modify root `AIOS-CHECKPOINT.md` only for the checkpoint.

**Interfaces:** Consumes M15 accepted source and hashes; produces isolated stage with the same R0 model and M1.5 IPC behavior.

- [x] Copy source, scripts, tests, user files, reference assets and Cargo manifests from M15, excluding generated `target`, `dist`, VM files; compare every copied file SHA-256 and verify `src/ipc.rs` retains its accepted hash.
- [x] Build generic user ELF prerequisites, run `cargo test --offline --locked --features m15-ipc-test` and the R0/M33 feature regression, and preserve command/exit/count/log hashes. Expect the M15 271-pass baseline, or investigate any changed count before proceeding.
- [x] Add a red `r1_capacity` test importing `R1_TASK_SLOTS`; expect missing-symbol compile failure from the copied M15 code. Task 2 writes its own red `R1_MAX_ENDPOINTS` test so Task 1 can turn green independently. Save first failure and Task 0 checkpoint.

### Task 1: Nine-task guest capacity and isolation

**Files:** Modify `src/task_workspace.rs`, `src/task_coordinator.rs`, `src/arch/ring.rs`, `Cargo.toml`; create `src/arch/r1_scheduler.rs`, `tests/r1_capacity.rs`, `user/r1-capacity-server.S`, `user/r1-capacity-client.S`, `dist/R1-TASK1.md`.

**Interfaces:** Produce `R1_TASK_SLOTS = 9`, feature-gated nine-context task directory/coordinator, and scheduler operations `spawn_client(workspace, image) -> Result<TaskIdentity, Error>`, `yield_current()`, `retire_task(task, reason)` used by later guest tasks. Existing two-context M15/M33 paths retain their prior feature selection.

- [x] Write host red tests for nine concurrent identities, tenth rejection, slot reuse and workspace preservation; run focused test and save expected failure.
- [x] Declare `r1-concurrent-test` in Cargo and implement conditional nine-slot directory/coordinator and a bounded nine-context scheduler that assigns distinct page roots and FPU save areas; reserve enough frames from the 256 MiB guest, with checked release after CR3 switch. Run focused host tests and UEFI build.
- [x] Build nine independent ring-3 capacity fixtures, then run fresh QEMU and one isolated VMware guest to prove eight clients plus server simultaneously live, preemption/FPU sentinels isolated, cancellation/fault/normal exit reclaim frames, and tenth task rejected. Save first failure and final serial/disk/inventory hashes; checkpoint Task 1.

### Task 2: R1 IPC capacity extension

**Files:** Modify `src/ipc_service.rs`, `src/arch/r1_scheduler.rs`; extend `tests/r1_capacity.rs`; create `dist/R1-TASK2.md`.

**Interfaces:** Feature-gated `R1_MAX_ENDPOINTS = 16` and `R1_MAX_IDENTITIES = 9`; preserve `IpcService::{create,grant,send,recv,close_task}` semantics and M1.5 default caps.

- [x] Write red host tests: one ingress plus eight client response endpoints, nine distinct task identities, tenth identity denial, seventeenth endpoint denial, wrong-workspace grant denial, stale handle and unrelated endpoint survival.
- [x] Implement R1 capacity selection without making M15 tests or image use the enlarged limits; run focused and full M15/R0/M33 host regressions.
- [x] Extend the nine-task QEMU/VMware capacity fixture to create and revoke all nine endpoints; confirm guest handles/grants and disk/VM isolation; checkpoint Task 2.

### Task 3: Versioned stream protocol and admission

**Files:** Create `src/inference/stream_protocol.rs`, `tests/r1_protocol.rs`, `dist/R1-TASK3.md`; export module from `src/inference/mod.rs`.

**Interfaces:** `Request::decode(bytes:&[u8]) -> Result<Request,ProtocolError>`, `Response::encode(&self,out:&mut [u8]) -> Result<usize,ProtocolError>`, `Request::validate(&self,expected_model_handle:u64) -> Result<(),ProtocolError>`; fixed LE fields and 256-byte maximum. Request ID is scoped to sender task generation; response carries ID, sequence and token or terminal status.

- [x] Write red tests for exact valid frame, truncation/extra bytes/version, `prompt_len+max_new_tokens>8`, zero or >4 generation, invalid token/model handle and fields that purport to carry task/workspace authority; save expected failure. Duplicate live IDs are tested by Task 5 admission state.
- [x] Implement checked decode/encode and typed errors; keep kernel-derived sender identity outside the wire authority. Run focused and full host suites, preserve hashes and checkpoint Task 3.

### Task 4: Incremental R0 decoder and independent reference

**Files:** Create `src/inference/incremental.rs`, `tests/r1_incremental.rs`, `reference/r1_stream_reference.py`, `reference/r1_expected.json`, `dist/R1-TASK4.md`.

**Interfaces:** `KvState::new()`, `IncrementalDecoder::prefill_one(&Model,&mut KvState,u16) -> Result<(),InferError>`, `IncrementalDecoder::decode_one(&Model,&mut KvState,&mut [f32;16]) -> Result<u16,InferError>`; `KvState::used_bytes() -> usize` and `clear()`. Position cap eight; per-client max512 bytes.

- [x] Independently calculate fixed prompt and 1–4 generated-token logits/tokens in Python, save exact input/model/reference hashes and numerical tolerance `1e-4 + 1e-4*abs(reference)`.
- [x] Write red Rust tests comparing each incremental position to Python and R0 full-sequence outputs, plus context overflow, nonfinite/invalid token, cleanup and partial-position failure atomicity.
- [x] Implement K/V cache and scalar step using R0 tensor order; run focused/full host tests, compare all logits and token IDs, then checkpoint Task 4. Do not call repeated full-sequence `infer` and label it incremental.

### Task 5: Shared server state machine

**Files:** Create `src/inference/stream_server.rs`, `src/inference/prefix_cache.rs`, `tests/r1_stream_server.rs`, `dist/R1-TASK5.md`.

**Interfaces:** `StreamServer::new(model:Model<'a>) -> StreamServer<'a>`, `admit(&mut self,sender_task:TaskIdentity,sender_workspace:WorkspaceId,request:Request,response_handle:u64) -> Result<(),ServiceError>`, `tick(&mut self,now:u64) -> Option<Emission>`, `cancel(&mut self,sender_task:TaskIdentity,request_id:u64) -> Result<(),ServiceError>`, `close_task(&mut self,sender_task:TaskIdentity)`, `stats(&self) -> Stats`; one active plus two waiting per client, max eight clients and 4096 global KV bytes.

- [x] Write red simulated-clock tests for 1/2/4/8 clients, arrival-order execution per client, queue/backpressure isolation, one terminal frame, response-full one-frame retention, forged response owner, cancellation in prefill/decode, client exit and task-slot generation reuse. Include same-workspace prefix hit, cross-workspace miss, cache reset, cache-first eviction and 4096-byte active-plus-cache ceiling.
- [x] Implement bounded per-client state, two-position prefill, one-token decode, oldest-short reservation, two-tick/eight-client batch close and checked KV charging/release. Add one prefix entry per workspace, max512 bytes each, keyed by model hash/workspace/exact prefix, evicted before active admission. Test that a long request cannot starve a short one across rounds.
- [x] Run focused/full host tests and save exact queue/KV maxima, first failures and checkpoint Task 5.

### Task 6: Ring-3 server, client and IPC wiring

**Files:** Create `user/r1-server.rs`, `user/r1-client.rs`; modify `src/arch/r1_scheduler.rs`, `scripts/build-user-rust.ps1`, `scripts/build-task-bundle.ps1`; create `dist/R1-TASK6.md`.

**Interfaces:** Supervisor starts one server and 1/2/4/8 clients; grants each client's workspace only to server ingress and grants server to each client response endpoint. Server reads `Request`, calls Task 5 state machine and sends `Response` through Task 2 IPC. No model math enters the kernel.

- [x] Write guest red fixture for unsupported R1 bootstrap/IPC wiring and preserve serial; verify existing M15 syscalls remain unchanged outside the R1 feature.
- [x] Build separate ring-3 server/client ELFs, immutable model asset and R1 root bundle. Add kernel boot grant installation and cancellation/exit/fault hooks, with metadata-only serial logging and checked user spans.
- [x] Run UEFI build and fresh 1/2/4/8-client QEMU smokes proving exact token streams, one terminal result and workspace-bound response; checkpoint Task 6.

### Task 7: QEMU correctness and negative matrix

**Files:** Create `scripts/test-r1-qemu.py`, `scripts/verify-r1-serial.py`, `dist/R1-QEMU.md`.

**Interfaces:** Fresh named two-disk QEMU runs for 1/2/4/8 actual clients; verifier checks sender/response ownership, token sequence, status and cache/frame accounting against independent reference.

- [ ] Run normal and mixed short/long streams, full ingress/response backpressure, forged/wrong-workspace handles, malformed frames, duplicate IDs, over-context rejection, cancellation at prefill/decode, client/server exit, fault and slot reuse. Run separate event-triggered short-request injections during long prefill and during long decode; require serial proof of the intended overlap, otherwise mark the run invalid. Preserve first failing serial.
- [ ] Fix causes, rerun failing case and related regressions; require no failure marker, exact reference tokens/logits and bound adherence. Compare EFI/root/boot/service hashes and changed LBAs; checkpoint Task 7.

### Task 8: Isolated VMware correctness and regression

**Files:** Create `scripts/test-r1-vmware.ps1`, `dist/R1-VMWARE.md`.

**Interfaces:** One independently named file-backed R1 VMware guest per scenario, never touching baseline VMs; same verifier and normal/negative matrix as Task 7.

- [ ] Capture baseline inventory, boot an R1 VM with dedicated file-backed boot/service disks, run 1/2/4/8 client scenarios and independent serial verifier, then stop only each owned VM.
- [ ] Compare pre/post inventory, boot/service hashes and changed service LBAs; save command/exit, source/model/script/ELF/EFI/root/serial hashes and full host/M15/R0/M33 regressions; checkpoint Task 8.

### Task 9: Benchmark and R1 acceptance

**Files:** Create `scripts/bench-r1.py`, `scripts/test-bench-r1.py`, raw `dist/r1-bench-*.csv`, `dist/R1-ACCEPTANCE.md`; modify `AIOS-TESTING.md`, append `AIOS-CHECKPOINT.md` atomically.

**Interfaces:** Fixed reference device/model/precision/mix; five warmed trials for each 1/2/4/8 clients and matched R0-style baseline. Report token/s, p50/p95 first token, p95 inter-token, tail and peak memory.

- [ ] Write a failing benchmark parser test for missing trial, missing metric, inconsistent model hash or nonmonotonic timestamps; implement CSV audit and percentile computation.
- [ ] Run baseline and R1 on the same guest allocation; save raw CSV and hashes. For each prefill/decode interference case, run separate cold/reset and same-workspace prewarm groups, and prove a different workspace never hits the private prefix cache. Require at least 30 valid request pairs per group; predeclare the long-stream interval bound as ≤2× solo long-request p95 before evaluating R1. Report short-client p95 first token, long-stream p95/max token gap, peak memory, failures/cancellations and pairs/s satisfying both bounds.
- [ ] Evaluate four-client target ≥1.5× baseline token/s and short-request p95 first token ≤2× single-request p95. If missed, report bottleneck and keep performance gate open; do not claim R1 PASS.
- [ ] Reconcile every design/milestone requirement with host, QEMU and VMware evidence; request one fresh whole-branch code review. Write acceptance report and update root testing/checkpoint only for gates actually passed. R2 and full M3.3 voice remain NOT RUN.
