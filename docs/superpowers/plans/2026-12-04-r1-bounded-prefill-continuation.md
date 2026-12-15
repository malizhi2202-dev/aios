# R1 Bounded Prefill Continuation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Evaluate a bounded no-token prefill continuation against the original R1 latency and throughput gates.

**Architecture:** Add a pure continue/yield policy and an opt-in guest feature. Use the existing StreamServer batch mask as the bound; leave kernel and model math unchanged. Restore exact pre-candidate hashes on rejection.

**Tech Stack:** Rust no_std guest and host tests, PowerShell build, independent Python serial auditors, QEMU and isolated VMware.

**Spec:** `docs/superpowers/specs/2026-12-04-r1-bounded-prefill-continuation-design.md`

## Global Constraints

- Original <=2x same-source solo latency and >=1.5x matched full-R0 throughput remain unchanged.
- Rust ring-3 inference only; no Ollama runtime.
- Unique file-backed guests and service disks; never touch existing VMs or physical disks.
- SHA-256, raw CSV, serial, changed LBAs and original VM inventory recorded; checkpoint atomically updated after each item.

## Review Focus

- Empty batch must yield: host policy test.
- No-token active batch may continue only within current bounded batch: host and guest tests.
- Pending replies at capacity must flush before continuation: host policy test.
- Full/cancel/exit/slot-reuse paths retain progress: full functional matrix after preliminary pass.
- A solo outlier cannot create a false <=2x result: three independent matched repetitions after preliminary pass.

---

### Task 1: Policy and feature wiring

**Files:** `src/bounded_prefill.rs`, `src/lib.rs`, `tests/r1_bounded_prefill.rs`, `Cargo.toml`, `scripts/build-user-rust.ps1`, `user/r1-server.rs`.

- [ ] Write failing policy tests for no-token active batch continuation, empty batch yield, produced-token batch continuation, and pending-cap flush.
- [ ] Add minimal pure policy and feature-gated guest call while preserving off-feature behavior.
- [ ] Run focused/full host suites; record source/log hashes and coverage boundary.

### Task 2: Preliminary guest and performance decision

- [ ] Build unique R1 solo/mixed-four and full-R0 images from same source, plus QEMU n1/n4 and isolated VMware n1/n4.
- [ ] Run independent exact-output, disk and VM-inventory verifiers; export 5 solo and 15 mixed short warmed samples.
- [ ] Audit unchanged latency and throughput thresholds. Reject and restore exact source on preliminary failure; rerun host and normal QEMU/VMware smoke.
- [ ] If preliminary passes, perform two more independent matched repetitions before full acceptance.

### Task 3: Full original-gate acceptance only after stable preliminary pass

- [ ] Run 21/21 QEMU and 21/21 isolated VMware negative/functional cases, 1/2/4/8 clients, four 30/30 pair groups, memory/KV/endpoint cleanup and original disk/inventory integrity.
- [ ] Record exact passing scope and hashes; only then mark R1 accepted and advance R2.

## Outcome 2026-12-04

Candidate REJECTED at Task 2 preliminary latency gate: matched VMware short/solo first-token p95 39816/2625 ns = 15.167x >2x. Full-R0 throughput, repetitions and Task 3 acceptance NOT RUN. Exact candidate source restoration and normal host/QEMU/isolated VMware smoke PASS. See R1-CONCURRENT-INFERENCE/dist/R1-BOUNDED-PREFILL-REJECTION-20261204-R1.md and R1-CONCURRENT-INFERENCE/dist/R1-BOUNDED-PREFILL-POSTREVERT-20261204-R1.md.
