# R1 Bounded Service Burst Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test whether avoiding repeated one-vCPU task rounds between bounded prefill and first token can meet the original R1 latency gate.

**Architecture:** Feature-gated bounded burst policy in the Rust guest service loop. Keep existing shared-page transport, `StreamServer` scheduling policy, model math and publication semantics.

**Tech Stack:** no_std Rust, offline host tests, PowerShell builds, independent Python audits, fresh QEMU and isolated VMware.

**Spec:** `docs/superpowers/specs/2026-12-04-r1-bounded-service-burst-design.md`

## Task 1: Pure burst policy and host tests

- [ ] Snapshot all candidate source/build files with SHA-256 and unique backup path.
- [ ] Write failing focused tests for continuing after prefill without an emission and stopping on idle, backpressure and cap; run them red.
- [ ] Implement small pure policy module with explicit cap and progress inputs; run focused green and full offline host suite.
- [ ] Record source/log hashes and atomic checkpoint. Normal guest unchanged at this point.

## Task 2: Feature-gated guest burst and functional smoke

- [ ] Wire a build feature only for the candidate; integrate policy into the Rust service loop while keeping shared-page scanning/cancellation, publish order and backpressure.
- [ ] Build offline unique n1/n4 candidate images; run fresh QEMU and isolated VMware exact-output, negative, disk SHA/LBA and VM inventory checks.
- [ ] Record build/serial/verifier/source hashes and atomic checkpoint. Fix defects before measuring performance.

## Task 3: Same-source preliminary and full gates

- [ ] Capture matched n1 and mixed-four warmed traces at one vCPU/256 MiB, model/f32 fixed; independently audit 5 solo and 15 mixed short samples and ≤2× p95.
- [ ] If failed: reject, restore exact source/build hashes, rerun full host and normal fresh QEMU/VMware smoke, checkpoint FAIL and leave R1 OPEN/R2 NOT RUN.
- [ ] If passed: repeat independent matched solo/mixed/full-R0 at least three times; run 1/2/4/8 matrix, 21+21, four cold/prewarm prefill/decode groups of ≥30 valid pairs, long-gap/memory/cancel/overload/isolation checks. Require ≥1.5× full-R0 throughput and all original gates before R1 PASS.

## Review focus

- A burst may not spin on absent input or full shared reply, exceed its step cap, bypass cancellation scans, or starve the long stream.
- No state or test may silently change the original benchmark workload or guest allocation.
- Each guest run uses its own file-backed disk and restores preexisting VMware inventory.

## Outcome 2026-12-04

Candidate REJECTED at Task 3 preliminary latency gate: matched VMware mixed short/solo warmed first-token p95 57,349/13,957 ns = 4.10898× >2×. Full-R0 throughput, repeats and full acceptance NOT RUN. Candidate runtime/build files exactly restored; normal full host, fresh QEMU n2 and isolated VMware n2 smoke PASS. The solo verifier selection bug found during this experiment was fixed and retained in the QEMU/VMware harnesses. See `R1-CONCURRENT-INFERENCE/dist/R1-BOUNDED-SERVICE-BURST-REJECTION-20261204-R1.md` and `R1-CONCURRENT-INFERENCE/dist/R1-BOUNDED-SERVICE-BURST-POSTREVERT-20261204-R1.md`.
