# R1 Shared-Page Doorbell Handoff Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test whether a bounded, kernel-verified handoff at shared-page `yield` can meet the unchanged R1 mixed-four latency gate while preserving Rust guest inference and existing isolation.

**Architecture:** Keep the single Rust ring-3 service and existing two-page per-client queues. At `yield`, the kernel inspects only live, current-generation mapped pages, selects a verified producer-to-consumer peer if runnable, and limits consecutive preferred dispatches to two before ordinary round-robin. The feature is benchmark-only and reversible.

**Tech Stack:** Rust `no_std` UEFI/ring-3, PowerShell build scripts, Python independent guest verifiers, QEMU and isolated VMware file-backed guests.

**Spec:** `docs/superpowers/specs/2026-12-04-r1-shared-doorbell-handoff-design.md`

## Global Constraints

- Original R1 mixed-four short first-token p95 <=2x same-source solo and matched full-R0 throughput >=1.5x remain unchanged.
- R1 OPEN and R2 NOT RUN until their existing gates pass; no R1-F/R1-P dependency change through this experiment.
- Use only unique isolated guest images and dedicated file-backed service disks, never physical passthrough or existing VM mutation.
- Keep benchmark output out of warmed requests; record raw CSV, source/EFI/root/disk/serial hashes and changed LBAs.
- The workspace is not a Git checkout. Snapshot every candidate file to a unique `dist/` backup, verify absolute paths, and restore exact SHA-256 on rejection.

## Review Focus

- A stale generation after slot reuse must not select the old client; test with old/new page generations and guest slot-reuse probe.
- A closed, corrupt or unmapped page must fall back without dereferencing a stale frame; host and guest negative tests own this.
- A foreign workspace or payload-forged task ID must not influence target selection; only kernel task/mapping records select peers.
- Two preferred turns must force a normal third turn even when both request and reply remain pending; host policy test owns this.
- An anomalous solo p95 sample must not make a single mixed run look acceptable; repeat independently and reject on a stable failure.

---

### Task 1: Pure handoff selection and bounded policy

**Files:** Reuse `src/handoff_budget.rs` and its existing `tests/handoff_budget.rs`; create `src/shared_handoff.rs`; modify `src/lib.rs` to expose the small pure eligibility module; test `tests/r1_shared_handoff.rs`.

**Interfaces:** The existing `HandoffBudget::allow(eligible: bool) -> bool` enforces the two-preference streak. New pure `shared_handoff::select_peer(current: Role, peers: &[EligiblePeer], cursor: usize) -> Option<TaskIdentity>` picks only a caller-validated peer; `EligiblePeer` contains a kernel-derived task identity and eligibility flag, not user payload bytes.

- [x] Write red host tests for kernel-supplied live/authorized/pending peer selection and rotating client order; existing `handoff_budget` tests cover the third-turn fallback. Page-state and workspace/identity validation belongs to Task 2's kernel integration.
- [x] Run focused tests and retain compile-red and assertion-red logs.
- [x] Implement the minimal pure no-alloc peer selection while reusing `HandoffBudget`, then run focused plus full host tests.
- [x] Save source/test/log SHA-256 and coverage boundary in a unique report and atomically append a checkpoint row.

### Task 2: Feature-gated kernel integration

**Files:** Modify `Cargo.toml`, `scripts/build-task-bundle.ps1`, `src/arch/ring.rs` and `src/arch/r1_scheduler.rs`; test host policy and dedicated guest probes.

**Interfaces:** `r1-shared-doorbell-handoff-probe` depends on `r1-shared-transport` and `r1-bench-guest-test`. `coordinator_yield` first saves caller state, then validates task/page generation and `Page::pending`, applies `HandoffBudget`, dispatches via `TaskCoordinator::dispatch_preferred` or `dispatch_next`, and preserves existing CR3/FPU switching. Kernel derives target from live `State.tasks` and shared-frame registrations.

- [ ] Add a red integration test or dedicated guest probe demonstrating that a committed shared request/reply changes the selected next task while an empty or stale pair does not.
- [ ] Add feature/build wiring and kernel validation. Restrict the feature to benchmark guests; non-feature source follows existing coordinator logic.
- [ ] Run focused/full host suites and fresh QEMU n1/n4 plus isolated VMware n1/n4 functional/negative checks, including slot reuse and disk/inventory integrity.
- [ ] Record all failures and final logs/hashes/checkpoint rows before advancing.

### Task 3: Uninstrumented matched performance decision

**Files:** Reuse `scripts/test-r1-stream-qemu.py`, `scripts/test-r1-vmware.ps1`, `scripts/audit-r1-solo-mixed.py`, `scripts/audit-r1-mixed4.py`; modify only if an actual verifier limitation appears.

- [ ] Build unique solo R1, mixed-four R1 and matched full-R0 images with the same model, f32 precision and one-vCPU/256-MiB allocation.
- [ ] Run fresh QEMU and isolated VMware for each, verify exact output, cleanup, unchanged dedicated disks and restored VM inventory.
- [ ] Export five warmed solo samples, fifteen warmed mixed short samples and five warmed throughput trials; audit independently.
- [ ] If preliminary mixed/solo p95 >2x or throughput <1.5x, mark candidate REJECTED, preserve all evidence, restore exact source hashes and run normal post-revert QEMU/VMware/host smoke. Stop this plan.
- [ ] If preliminary gates pass, run at least two more independent matched repetitions. Reject if any repetition fails or depends on a solo outlier.

### Task 4: Full acceptance only after stable preliminary pass

**Files:** Existing R1 guest test scripts and reports; `AIOS-CHECKPOINT.md`, `AIOS-TESTING.md`, `AIOS-MILESTONES.md` only after each applicable gate actually passes.

- [ ] Run current-source 21/21 QEMU and 21/21 isolated VMware functional/negative matrix, 1/2/4/8 clients, cancel/pressure/exit/fault/slot-reuse/cross-workspace probes and full host suite.
- [ ] Run four prefill/decode × cold/prewarm event-triggered groups with 30/30 valid overlapping pairs each and fresh solo bounds.
- [ ] Verify peak memory, KV/frame/endpoint cleanup, exact model tokens, disk SHA-256/LBA integrity, original VM inventory, all source and artifact hashes, and worst-of-three performance.
- [ ] Only when every original R1 gate is proven, atomically record R1 acceptance and then continue sequentially to R2. Otherwise retain R1 OPEN and R2 NOT RUN.

## Outcome 2026-12-04

Candidate REJECTED at Task 3 preliminary gate: matched VMware short/solo p95 34746/4408 ns = 7.8825x >2x. Task 4 NOT RUN. Candidate files restored and normal host/QEMU/VMware smoke PASS. See R1-CONCURRENT-INFERENCE/dist/R1-SHARED-DOORBELL-REJECTION-20261204-R1.md and D:\ai\aios\R1-CONCURRENT-INFERENCE\dist\R1-SHARED-DOORBELL-POSTREVERT-20261204-R1.md.

