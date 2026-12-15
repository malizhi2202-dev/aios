# R1 Shared Reply Wait Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove empty shared-reply polling clients from the runnable set while preserving exact ownership and original R1 gates.

**Architecture:** Reuse TaskCoordinator::block_on_ipc/wake_ipc with kernel-owned generation-tagged reply handles. A new R1-only syscall atomically validates and blocks; server yield checks committed replies and wakes exact clients.

**Tech Stack:** Rust no_std UEFI/ring-3 and host tests, PowerShell builds, independent Python guest verifiers, QEMU and isolated VMware.

**Spec:** `docs/superpowers/specs/2026-12-04-r1-shared-reply-wait-design.md`

## Global Constraints

- Original <=2x latency and >=1.5x matched full-R0 throughput gates remain unchanged.
- Rust ring-3 engine only; no Ollama runtime.
- Unique file-backed QEMU/VMware guests and dedicated service disks; no existing VM mutation or physical passthrough.
- Record raw logs, SHA-256, changed LBAs, original VM inventory, coverage bounds and atomic checkpoint rows.

## Review Focus

- Lost wakeup at empty-page check/block transition: pure policy and guest race probe.
- Closed/stale/unmapped page: refuse block without stale-frame dereference; guest negatives.
- Foreign workspace or forged handle: kernel-owned identity and channel validation; host and guest tests.
- Server exit/fault while clients wait: wake and retire without deadlock; guest negatives.
- Stale waiter after slot reuse: new generation handle cannot wake old identity; host and guest tests.

---

### Task 1: Policy and coordinator safety tests

**Files:** `src/shared_reply_wait.rs`, `src/lib.rs`, `tests/r1_shared_reply_wait.rs`.

- [ ] Write failing tests for current empty/open wait, already-readable ready, stale/closed/foreign/unmapped/server-dead retry, and exact generation wake.
- [ ] Implement minimal no-alloc predicate using existing Page::pending and TaskCoordinator; run focused/full host suites.
- [ ] Record scoped hashes/logs/checkpoint.

### Task 2: Feature-gated guest/kernel integration

**Files:** `Cargo.toml`, build scripts, `src/arch/ring.rs`, `src/arch/r1_scheduler.rs`, `user/r1-bench-client.rs` and generic R1 clients if the full matrix is run.

- [ ] Add feature only for shared transport benchmark guests; snapshot files first.
- [ ] Add atomic wait syscall, kernel-owned generation/mapping/identity checks, server-yield wake and server-exit cleanup.
- [ ] Run fresh QEMU n1/n4 and isolated VMware n1/n4; test empty/ready/stale/closed/foreign/exit/slot-reuse/pressure cases with independent serial verifiers.
- [ ] Record failures, source/log/disk hashes and exact coverage boundary.

### Task 3: Original performance decision

- [ ] Run matched one-vCPU/256-MiB solo R1, mixed-four R1 and full-R0 guests in QEMU and isolated VMware.
- [ ] Export five solo and fifteen mixed short warmed samples, exact tokens and throughput; audit independently.
- [ ] Reject and exact-restore on preliminary >2x latency or <1.5x throughput, then run post-revert host/QEMU/VMware smoke.
- [ ] On preliminary pass, repeat twice and then run full 21+21 functional/negative and four 30-pair groups before any R1 PASS.

## Outcome 2026-12-04

Candidate REJECTED at Task 3 preliminary latency gate: matched VMware mixed short/solo first-token p95 33474/2044 ns = 16.3767x >2x. Full-R0 throughput, repeated performance, full 21+21 and 30-pair acceptance NOT RUN. Candidate source exact-restore and normal full host/QEMU/isolated VMware n2 smoke PASS. See R1-CONCURRENT-INFERENCE/dist/R1-SHARED-REPLY-WAIT-REJECTION-20261204-R1.md and R1-CONCURRENT-INFERENCE/dist/R1-SHARED-REPLY-WAIT-POSTREVERT-20261204-R1.md.
