# R1 Short Round-Trip Candidate Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test a combined kernel-authorized client/service lease and Rust short-request service path against the unchanged R1 performance gate.

**Architecture:** The kernel owns exact shared-channel lease identity and a bounded dispatch budget. The Rust service consumes a read-only kernel hint and gives the leased short request bounded priority, then publishes its first token immediately. Feature-gated in-memory counters prove activation and failure location without warmed serial writes.

**Tech Stack:** no_std Rust guest/kernel, PowerShell build harness, Python independent serial audit, QEMU, isolated VMware file-backed guest.

**Spec:** `docs/superpowers/specs/2026-12-04-r1-short-roundtrip-candidate-design.md`

## Global Constraints

- Preserve one vCPU, one shared Rust service, current model/protocol/KV quota, original R1→R2 dependency, <=2x mixed/solo p95 and >=1.5x matched full-R0 throughput.
- Only unique dedicated file-backed guest disks; no physical passthrough, no changes to existing VMs, no timers.
- Test first, keep raw logs and SHA-256, atomically update `AIOS-CHECKPOINT.md` after each task, never mark unrun gates PASS.
- Exact-backup every runtime/build file before candidate edits. Reject and restore on failed preliminary gate, then full normal host and fresh QEMU/VMware smoke.

## Files

- `src/short_roundtrip.rs`: pure bounded lease and hint policy, host tested.
- `src/arch/r1_scheduler.rs`, `src/arch/ring.rs`: kernel mapping checks, preference and summary counters.
- `src/inference/stream_server.rs`, `user/r1-server.rs`: bounded short hint, batch selection/first-token publication and trace counters.
- `Cargo.toml`, `src/lib.rs`, `scripts/build-task-bundle.ps1`: opt-in feature and guest cfg wiring.
- `tests/r1_short_roundtrip.rs`: negative and fairness policy tests.
- `scripts/audit-r1-short-roundtrip.py`: independent activation and timing audit.

## Task 1: Policy proof

- [ ] Save exact pre-candidate source hashes/backups and record them.
- [ ] Add host tests for exact owner, wrong workspace/generation, stale page, cap, exit/reuse, wrong reply and long fairness; run red.
- [ ] Implement minimal pure policy; run focused green and full host suite.
- [ ] Save logs/hashes and atomically checkpoint scoped outcome.

## Task 2: Guest wiring and functional proof

- [ ] Feature-gate kernel and service integration, including end-of-run counters and bounded hint.
- [ ] Run host suite and UEFI build; fix failures.
- [ ] Run fresh QEMU/isolated VMware n2, mixed-four and relevant negative probes; verify exact output, disk LBAs/hash, inventory.
- [ ] Save raw logs/hashes and atomically checkpoint scoped outcome.

## Task 3: Performance decision

- [ ] Run matched one-vCPU VMware solo/mixed-four same-source raw audit with exactly five/15 warmed samples and mechanism counters.
- [ ] If latency <=2x, run full-R0 throughput and repeated/full matrix; otherwise reject candidate and restore exact runtime/build source.
- [ ] On rejection run full normal host suite and fresh QEMU/VMware n2 smoke, verify source/disk/inventory hashes, append outcome/checkpoint and keep R1 OPEN, R2 NOT RUN.