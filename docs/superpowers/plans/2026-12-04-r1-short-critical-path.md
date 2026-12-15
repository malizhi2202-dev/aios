# R1 Short Critical Path Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test measured batch-window and reply-hold delays against the original R1 release gate.

**Architecture:** Feature-gated short-request batch-window bypass in the Rust StreamServer plus immediate publication after a buffered first token in the Rust guest loop. Kernel, model math and shared-page protocol stay unchanged.

**Tech Stack:** Rust no_std host/guest, PowerShell, independent Python audits, QEMU and isolated VMware.

**Spec:** `docs/superpowers/specs/2026-12-04-r1-short-critical-path-design.md`

## Global Constraints

- Original <=2x short p95 and >=1.5x matched full-R0 throughput targets unchanged.
- Rust guest inference only; no Ollama runtime.
- Unique file-backed disks and isolated guests; original VM inventory must be restored.
- Record red/green/full host tests, raw performance CSV/JSON, SHA-256, disk LBAs and atomic checkpoint after each item.

## Review Focus

- Short request admitted after a batch closes must not be starved by stale batch mask: host ordering test.
- Long-only work must retain original bounded window and forward progress: host test.
- First-token publication must preserve response sequence/terminal order and backpressure: host/guest tests.
- Cancellation, slot reuse, foreign workspace and pressure must retain existing isolation: full matrix after preliminary pass.
- One anomalous solo sample must not decide release: three independent repetitions after preliminary pass.

---

### Task 1: Short-aware batch window

- [ ] Snapshot candidate files; write failing host test for short bypass and long-only original window.
- [ ] Add explicit feature-controlled constructor/field; run focused and full host tests.
- [ ] Record test/log/source hashes and checkpoint.

### Task 2: Prompt first-token flush and guest smoke

- [ ] Write pure host policy red test for first-token flush versus other events and pending cap.
- [ ] Feature-wire guest build flags and first-token flush; preserve off-feature path.
- [ ] Run fresh QEMU and isolated VMware n1/n4 independent exact-output, disk/inventory and negative smoke.
- [ ] Record all failures/coverage/hashes and checkpoint.

### Task 3: Matched preliminary performance

- [ ] Build unique R1 solo/mixed-four and matched full-R0 guests from same source/model/precision and one-vCPU/256-MiB settings.
- [ ] Export 5 solo and 15 mixed warmed short rows and five throughput trials; independent audit.
- [ ] On preliminary failure, reject and exact-restore source then full host + normal QEMU/VMware smoke; leave R1 OPEN/R2 NOT RUN.
- [ ] On pass, repeat twice and run full 21+21 plus four 30-pair groups before any R1 PASS.

## Outcome 2026-12-04

Candidate REJECTED at Task 3 preliminary latency gate: matched VMware mixed short/solo warmed first-token p95 27703/1323 ns = 20.9395x >2x. Full-R0 throughput, repeats and full acceptance NOT RUN. Candidate files exactly restored; normal full host, QEMU n2 and isolated VMware n2 smoke PASS. See R1-CONCURRENT-INFERENCE/dist/R1-SHORT-CRITICAL-PATH-REJECTION-20261204-R1.md and R1-CONCURRENT-INFERENCE/dist/R1-SHORT-CRITICAL-PATH-POSTREVERT-20261204-R1.md.
