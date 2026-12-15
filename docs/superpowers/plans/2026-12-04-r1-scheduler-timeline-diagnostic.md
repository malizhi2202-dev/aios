# R1 Scheduler Timeline Diagnostic Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Identify task-switch residency during the known R1 mixed short first-token delay.

**Architecture:** Feature-gated fixed-buffer TSC switch events in the kernel, dumped only after benchmark tasks retire, joined offline with existing service and client traces. Restore exact candidate files after the diagnostic.

**Tech Stack:** Rust UEFI/ring-3, Python independent audit, PowerShell, QEMU and isolated VMware.

**Spec:** `docs/superpowers/specs/2026-12-04-r1-scheduler-timeline-diagnostic.md`

## Global Constraints

- Diagnostic output never counts as release performance proof or changes <=2x/1.5x targets.
- Only unique file-backed guests/disks; preserve original VM inventory.
- No serial writes during warmed requests; fixed buffer overflow is a test failure.
- Record raw source/build/guest/audit SHA-256, disk LBAs, coverage bounds and atomic checkpoint rows.

## Review Focus

- Buffer overflow must fail explicitly, not silently drop switches.
- TSC rows must be monotonic and slot IDs in live range.
- TSC joins must use exact request interval, not mixed p95 components.
- Instrumentation must be reverted with exact source hashes after evidence capture.

---

### Task 1: Instrument and red/green guest check

- [ ] Snapshot source/build files and add a failing verifier for missing scheduler trace marker.
- [ ] Add feature-gated fixed-buffer switch recording and final dump; no warmed serial writes.
- [ ] Run focused host/UEFI checks, fresh QEMU mixed-four and isolated VMware mixed-four exact-output/disk checks.
- [ ] Record logs/hashes/checkpoint.

### Task 2: Independent timeline audit and restoration

- [ ] Parse warmed client/service/scheduler TSC events, validate monotonicity and count slots/switches in the same request windows.
- [ ] Write diagnostic report with exact limits; do not promote instrumented times to release PASS.
- [ ] Restore exact source hashes and rerun normal host/QEMU/isolated VMware smoke; checkpoint next implementation target.
