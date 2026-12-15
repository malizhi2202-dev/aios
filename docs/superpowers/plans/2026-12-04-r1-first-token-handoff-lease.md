# R1 First-Token Handoff Lease Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test a bounded, authorized client/service lease against the unchanged R1 mixed-four first-token target.

**Architecture:** Pure no_std lease policy plus feature-gated kernel dispatch selection using existing `SharedChannel`/`Page::pending` metadata. One CPU, one Rust service, original shared-page data ABI and model.

**Tech Stack:** no_std Rust, offline host tests, PowerShell, independent Python audits, fresh QEMU and isolated VMware.

**Spec:** `docs/superpowers/specs/2026-12-04-r1-first-token-handoff-lease-design.md`

## Task 1: Pure bounded lease policy

- [ ] Back up candidate runtime/build files and record exact hashes; no Git worktree exists in this workspace.
- [ ] Add red host tests for claim, owner reply, wrong reply, finite no-reply budget and invalidate on exit/stale generation.
- [ ] Implement the smallest policy module without kernel/frame access; run focused green and full offline host suite.
- [ ] Record hashes/logs and atomic checkpoint. Guest NOT RUN at this point.

## Task 2: Kernel-authorized shared-page handoff

- [ ] Feature-gate lease state and build flags. Resolve task identity, workspace and generation from live kernel task/channel records; never from payload.
- [ ] On client yield, validate request pending then claim/prefer service. On service yield, validate current reply pending then prefer exact client; otherwise bounded service redispatch or round-robin fallback. Clear lease on close/retire/fault/slot reuse.
- [ ] Run focused/full host tests, release UEFI build, fresh QEMU and isolated VMware n1/mixed-four exact-output and negative checks; verify disk SHA/LBAs and original VM inventory.
- [ ] Atomic checkpoint with all failures, source and raw log hashes.

## Task 3: Performance and complete acceptance gates

- [ ] Build same-source n1/mixed-four/full-R0 guests at one vCPU/256 MiB, fixed model/f32; independently audit five warmed solo and fifteen mixed short samples against ≤2×.
- [ ] On preliminary failure: reject candidate, exact-restore runtime/build files, rerun full normal host and fresh QEMU/isolated VMware smoke, checkpoint R1 OPEN/R2 NOT RUN.
- [ ] On preliminary pass: three independent matched repetitions plus 1/2/4/8 throughput/tail/memory, 21+21 QEMU/VMware functional-negative matrix, four cold/prewarm prefill/decode ≥30 valid pairs, long-gap, cancellation, overload, workspace and slot-reuse gates. Require ≥1.5× full-R0 token/s and every original gate before R1 PASS.

## Review focus

- A lease cannot outlive task/channel generation or authorize a foreign workspace.
- A reply for another client cannot steal the lease; all other runnable tasks get a turn by the cap.
- No serial writes in warmed measurements, no physical disk passthrough, and no existing VM mutation.

## Outcome 2026-12-04

Candidate REJECTED at Task 3 preliminary latency gate: matched VMware mixed short/solo warmed p95 25,158/2,044 ns = 12.3082× >2×. Full-R0 throughput, repeats and full acceptance NOT RUN. Candidate runtime/build sources exactly restored; normal full host, fresh QEMU n2 and isolated VMware n2 smoke PASS. See `R1-CONCURRENT-INFERENCE/dist/R1-FIRST-TOKEN-LEASE-REJECTION-20261204-R1.md` and `R1-CONCURRENT-INFERENCE/dist/R1-FIRST-TOKEN-LEASE-POSTREVERT-20261204-R1.md`.
