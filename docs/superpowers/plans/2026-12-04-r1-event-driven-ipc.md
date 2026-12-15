# R1 Event-Driven IPC Wait Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove empty-waiting R1 clients from the runnable queue using exact-handle IPC readiness, then test the unchanged four-client Rust inference release gates.

**Architecture:** Keep bounded nonblocking IPC send/recv and add syscall 127 to wait atomically for endpoint readability. The coordinator tracks one exact-handle wait per task; successful sends wake owners only after commit. Start as a feature-gated R1 guest performance candidate, extend exit/cancel semantics before any release claim.

**Tech Stack:** no_std Rust in the AIOS kernel and ring-3 guest, existing offline Cargo toolchain, independent QEMU and isolated VMware guest verifiers.

**Spec:** `docs/superpowers/specs/2026-12-04-r1-event-driven-ipc-design.md`

## Global Constraints

- Keep the self-written Rust inference engine; no Ollama, vLLM or SGLang runtime dependency.
- Preserve the original mixed-four short first-token p95 <=2x same-source solo and throughput >=1.5x full-R0 gates; no R1 PASS from a partial run.
- Keep IPC queue depth 4, max message 256 bytes, 16 endpoints, nine live identities and existing workspace/handle-generation authorization.
- Use only fresh dedicated file-backed QEMU/isolated VMware guests, no physical disk passthrough, and restore the preexisting VM inventory after each run.
- No timer-based waiting or scheduled automation. Do not edit R2 dependencies or claim real-model/ASR completion.
- Source tree has no Git repository; do not include commit steps. Use unique evidence filenames, hashes and atomic checkpoint rows.

## Review Focus

- A message arrives between empty `recv` and `wait`: wait returns ready immediately, with no lost wake.
- A batch send fails all-or-nothing: it wakes no task and changes no queue.
- A stale handle is reused: it cannot wake the old waiter or cross a workspace boundary.
- A waiting task is cancelled or its peer exits: it is not resurrected, and blocked clients get a bounded closed-service result.
- The last runnable task tries to sleep: syscall returns -11 and leaves it running, avoiding an all-blocked deadlock.

---

### Task 1: Coordinator wait state

**Files:** Modify `R1-CONCURRENT-INFERENCE/src/task_coordinator.rs`; test `R1-CONCURRENT-INFERENCE/tests/task_coordinator.rs`.

**Interfaces:** Add `TaskStatus::WaitingIpc`, `TaskSlot.wait_handle: Option<u64>`, `block_on_ipc(task: TaskIdentity, handle: u64) -> Result<(), Error>`, `wake_ipc(handle: u64) -> Option<TaskIdentity>`, and `wake_all_ipc() -> [Option<TaskIdentity>; MAX_TASKS]` for the kernel to set closed return codes after peer exit. Preserve summary status codes 0..6; new status uses 7. `dispatch_next` ignores waiting slots.

- [x] Write tests for exact-handle wait/wake once, no wake after cancel, round-robin skipping waiters, status code 7, and refusing to block the last runnable task.
- [x] Run `cargo test --offline --locked --features r1-concurrent-test --test task_coordinator`; confirm the new tests fail before implementation.
- [x] Implement the coordinator transitions without user-controlled identity or timer state.
- [x] Rerun the focused test and complete host suite; record source/test/log SHA-256.

### Task 2: IPC readiness and kernel syscall 127

**Files:** Modify `R1-CONCURRENT-INFERENCE/src/ipc_service.rs`, `src/lib.rs`, `src/arch/r1_scheduler.rs`, and `src/arch/ring.rs`; create `src/ipc_wait.rs` and `tests/ipc_wait.rs`; test `tests/ipc_service.rs` and `tests/ipc_guest_policy.rs`.

**Interfaces:** Add `IpcService::readable(handle: u64, owner_task: TaskIdentity, owner_workspace: WorkspaceId) -> Result<bool, IpcError>`. `src/ipc_wait.rs` exposes `wait_readable`, `send_and_wake` and `send_batch_and_wake` over `IpcService` and `TaskCoordinator`, so the atomic ordering is host-testable. Add a kernel R1 `IPC_WAIT_READABLE` syscall 127 taking the endpoint handle in `rdi`; it validates ownership, rechecks readable, blocks the current coordinator task only if another is runnable, and resumes with 0 on committed message or -32 on service exit. Successful `send` and `send_batch` wake only matching exact-handle owners after commit; failed sends do not wake. The wait stores no user pointer.

- [ ] Write red tests for ready-before-wait, empty wait, wrong workspace, stale generation, atomic batch failure, one wake after successful batch, close/exit wake, and the last-runnable guard.
- [ ] Run focused IPC/coordinator tests and confirm expected red failures.
- [ ] Implement the kernel path and wake transitions, including updating the paused syscall's return register and preserving existing 84/85 semantics.
- [ ] Run focused tests and the full offline host suite. Record exact hashes and negative-test evidence.

### Task 3: Guest opt-in and failure-path coverage

**Files:** Modify `R1-CONCURRENT-INFERENCE/user/r1-bench-client.rs`, `user/r1-client.rs`, `user/r1-server.rs`, `scripts/build-user-rust.ps1`, `scripts/build-task-bundle.ps1`, `Cargo.toml`; test `tests/ipc_guest_policy.rs` and existing guest verifiers.

**Interfaces:** Feature `r1-ipc-wait-probe` enables client `call(127, reply_handle, 0, 0)` after empty `recv`. A 0 result loops immediately to `recv`; -32 follows the existing closed-service branch; -11 yields as a safe fallback. The server remains nonblocking while any active, waiting, retry or pending response work exists. Keep the default non-probe guest behavior bit-for-bit equivalent until this candidate passes.

- [ ] Add a red policy test for the opted-in guest wait call and its 0/-11/-32 handling; add a guest negative probe for bad/stale/foreign handles.
- [ ] Build probe images offline and run fresh n1 and mixed-four QEMU plus isolated VMware functional/serial/disk tests with five warmed trials per client.
- [ ] Audit same-source mixed short first-token p95 against <=2x solo. If it fails, revert candidate, verify exact retained source hashes, run full host and normal QEMU/VMware smoke, and append a FAIL checkpoint row; stop this candidate.
- [ ] If a preliminary run passes, repeat at least three fresh matched solo/mixed/full-R0 guest sets, verify throughput >=1.5x, and preserve all raw records including failures. One pass is not acceptance.

### Task 4: Release-scope regressions if Task 3 remains promising

**Files:** Existing Task7/Task8 matrix runners, pair/solo benchmark scripts, `AIOS-TESTING.md`, `AIOS-CHECKPOINT.md`; add unique report under `R1-CONCURRENT-INFERENCE/dist/`.

**Interfaces:** No gate or ABI change beyond Task 2/3. Cancel, pressure, exit, fault, slot reuse and foreign-workspace cases must all use the candidate implementation, not the old source.

- [ ] Run fresh 21/21 QEMU and 21/21 isolated VMware positive/negative matrices; fix and rerun any failure.
- [ ] Run fresh solo short/long and four event-triggered prefill/decode × cold/prewarm groups with 30/30 measured overlaps; compare both applicable solo-relative bounds.
- [ ] Run full-R0/R1 1/2/4/8 raw matrix and three independent mixed-four repeats; independently audit throughput, p50/p95 first-token, token gaps, tail, memory, cancellation/failure and disk hashes/LBAs.
- [ ] Review raw evidence against every original gate. Keep R1 OPEN if any gate fails; only then update milestone/testing/checkpoint atomically with status, logs, hashes, coverage boundary and next step.
