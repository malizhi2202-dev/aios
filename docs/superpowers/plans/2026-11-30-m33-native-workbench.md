# M3.3 Native Guest Workbench Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking. Execution is approved for the current agent, one sub-item at a time.

**Goal:** Deliver an AIOS guest-native graphical workbench for Chinese/English text requests, task status, approvals, recovery, and workspace artifacts; connect real voice input after the guest ASR dependency passes.

**Architecture:** Build M3.3 from a clean copy of M3.2 in M33-NATIVE-WORKBENCH. Add a UEFI GOP handoff and bounded software renderer, then guest keyboard/Pinyin input, then a ring-3 workbench that calls supervisor-owned task and approval APIs. Voice capture is a separate subproject and full voice acceptance waits for the existing on-guest inference track.

**Tech Stack:** Rust 1.85, no_std x86_64 UEFI guest, existing Assembly ring-3 fixtures, PowerShell/Bash, QEMU, VMware Workstation 17.6.2.

**Spec:** ../specs/2026-11-30-m33-native-workbench-design.md

## Global Constraints

- Run M3.3 only in D:\ai\aios\M33-NATIVE-WORKBENCH, copied from accepted M32-APPROVAL-RECOVERY without target or dist.
- Keep M31 and M32 accepted source/evidence unchanged.
- All task submission, task/workspace identity, approval, cancellation, recovery, and artifact authorization stay inside the guest.
- Use only fresh dedicated VMs and file-backed virtual disks; pass through no physical disk and modify no existing VM.
- The user flow is graphical; use no terminal-first product interface, no timer-based task scheduling, no network-dependent ASR, and no 3D graphics requirement.
- Keep ring 3 out of raw device I/O and supervisor-only approval interfaces.
- Preserve positive and negative logs, hashes, coverage boundaries, and exact next action; atomically update AIOS-CHECKPOINT.md after each sub-item.
- Do not mark an unrun test or incomplete voice dependency PASS.

## Review Focus

- Invalid GOP descriptors, arithmetic overflow, unsupported pixel format, and framebuffer beyond the kernel mapping must fail closed; test in display.
- Keyboard IRQ, queue saturation, key release, and malformed scan sequences must not corrupt UI state; test in input.
- Chinese composition and UTF-8 request limits must preserve reviewed text; test in input and workbench.
- A child task must not list private workspaces or approve/cancel another task; test denial in workbench.
- Unknown or ambiguous intents and low-confidence transcripts must not invoke a capability; test in workbench and voice.

---

## Plan Set and Execution Order

1. Complete the isolated-stage setup in this plan.
2. Follow Display, Input, Workbench, and Voice subplans in order. Display and Input can be built independently after stage setup; Workbench integrates both.
3. The Voice plan may build and test capture before R2, but voice-to-task is not accepted until the guest ASR model/runtime passes its own fixed-vector tests.
4. Run final QEMU and fresh-VM VMware gates only after all subplans are complete. M3.3 remains IN PROGRESS until typed and voice paths both pass.

Subplans:

- 2026-11-30-m33-display.md
- 2026-11-30-m33-input.md
- 2026-11-30-m33-workbench.md
- 2026-11-30-m33-voice.md

### Task 0: Isolated M33 baseline and checkpoint writer

**Files:**
- Create: M33-NATIVE-WORKBENCH/Cargo.toml, Cargo.lock, src/, tests/, user/, scripts/, docs/
- Create: .superpowers/sdd/2026-11-30-m33-native-workbench/progress.md
- Create: M33-NATIVE-WORKBENCH/scripts/update-checkpoint.ps1
- Modify: AIOS-CHECKPOINT.md

**Interfaces:**
- Consumes accepted M32 source, tests, scripts, and design evidence.
- Produces a clean M33 copy, immutable SHA-256 source manifest, unique checkpoint subitem IDs, and an atomic updater that edits only the M3.3 row.

- [ ] **Step 1: Copy the accepted baseline**

Copy M32-APPROVAL-RECOVERY into M33-NATIVE-WORKBENCH, excluding target, dist, and transient build output. Do not overwrite an existing M33 directory. Record relative paths and SHA-256 hashes for every copied source, test, manifest, and script file. Add feature m33-workbench = ["approval-recovery-test"] and prove default M32 features remain unchanged.

- [ ] **Step 2: Test the checkpoint updater on a disposable fixture**

Create a checkpoint fixture containing one M3.3 row and unrelated rows. Verify it replaces exactly one M3.3 row, rejects duplicate/missing IDs and paths outside D:\ai\aios, writes a same-directory temporary file, and preserves a unique backup via atomic replace. Save red and green logs under M33-NATIVE-WORKBENCH/dist/checkpoint/.

- [ ] **Step 3: Mark the stage active**

Add the initial M3.3 row to AIOS-CHECKPOINT.md as IN PROGRESS with the accepted design hash, baseline manifest path/hash, exact fixture command, NOT RUN coverage, and next item M33-DISPLAY-GOP. Keep M3.2, M4.x, and RELEASE-INTEGRATED unchanged.

## Guest Integration Contract

The Display plan defines BootDisplayInfo and DrawCommand. The Input plan defines InputEvent and its bounded queue. The Workbench plan owns syscalls 60–66 and 68 plus the typed intent schema; syscall 68 lets a running task request its own durable approval checkpoint. Only the designated ring-3 workbench image may call supervisor UI syscalls; task IDs/workspaces are resolved from kernel state. The Voice plan owns audio syscalls 67, 69, and 70 and defines a fixed PCM capture buffer and AsrProvider boundary; the workbench submits only reviewed transcripts through the same text parser.

## Final Integration Gate

- [ ] Build the M33 EFI image and ISO from current M33 source; record toolchain, exact commands, ISO hash, boot ELF hashes, and manifest.
- [ ] Run host positive/negative suites from every subplan and the full M33 host suite; preserve first failure and each retest.
- [ ] Run the same M33 image in QEMU with a new file-backed disk set. Assert text request, approval denial, cancel, recovery, artifact, and device-failure markers.
- [ ] Run a fresh VMware Workstation EFI guest with new file-backed boot/service disks, mks.enable3d = FALSE, and svga.autodetect = TRUE. For voice, enable HDA virtual sound and connect guest input. Record baseline VM inventory and restore it after stopping only the M33 VMX.
- [ ] Capture the visible UI with vmrun captureScreen and save it under the unique M33 run directory. Use VMware console keyboard to enter Chinese and English text, inspect task/approval state, and approve/cancel inside the guest. For voice, capture a live guest-visible microphone utterance and verify its transcript reaches the same parsed intent.
- [ ] Compare boot VMDK before/after and audit changed service LBAs against M32-derived declared windows. Reject any VMX physical-drive reference.
- [ ] Write M33-NATIVE-WORKBENCH/dist/M3.3-ACCEPTANCE.md with each gate, exact command, hashes, screenshot, failure history, VMware/QEMU results, and NOT RUN boundaries. Mark M3.3 PASS only after text and real on-guest ASR voice paths pass. Otherwise retain IN PROGRESS/BLOCKED and the exact dependency.
- [ ] Update AIOS-CHECKPOINT.md and AIOS-TESTING.md atomically. Verify accepted M31/M32 evidence remains unchanged.
