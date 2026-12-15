# M3.1 Task Workspaces Implementation Plan

**Goal:** Concurrently run A and B with private files and browser sessions, task-scoped quotas, and webpage, spreadsheet, and document capabilities.

**Architecture:** Isolated `M31-TASK-WORKSPACES` stage based on the accepted M2.3 stage. Use supervisor-assigned task/workspace identities, shared installed providers with per-invoker workspace authorization, bounded resource accounting, and a workspace-keyed browser session store. Integrate the existing network policy behind a page-fetch adapter and exercise it against an isolated local peer. No terminal-first flow, screenshot/mouse control, physical disk, existing VM changes, or scheduled timers.

**Spec:** `docs/superpowers/specs/2026-11-30-m31-task-workspaces-design.md`

## Task 1: Isolated stage and workspace identity / quota core

- Copy the M2.3 source, tests, lockfile, and required fixtures into `M31-TASK-WORKSPACES`; exclude `target` and prior `dist`. Record the source-tree hash manifest.
- Add RED host tests for unique supervisor identities, task-to-workspace resolution, duplicate/zero IDs, quota boundary, atomic quota exhaustion, task exit revocation, and no caller-supplied identity.
- Implement a bounded task directory and quota accounting with checked arithmetic and release-on-exit.
- Run focused tests and the copied M2.3 regression; preserve both RED and green logs and hash the changed sources.
- Atomically checkpoint status, evidence, coverage boundary, and Task 2.

## Task 2: Shared app authorization with per-workspace caller context

- Add RED tests showing two workspace tasks can resolve the same installed app while a task cannot claim a different workspace; include stale/revoked task and unknown capability negatives.
- Extend the registry/service API to resolve a provider using kernel task identity and the task directory's workspace. Preserve M2.3 one-task behavior in its original stage.
- Run registry, package-loader, and full host regressions; checkpoint before Task 3.

## Task 3: Workspace files and browser session isolation

- Add RED tests for equal file paths with different bytes, cross-workspace read/write denial before device access, browser session separation by workspace, session quota exhaustion, and session cleanup on task exit.
- Implement task-bound file and browser-session services; use the shared identity directory rather than caller-supplied owner arguments.
- Run focused tests, file-store regressions, and fault/fence tests; checkpoint before Task 4.

## Task 4: Bounded task coordination and fair single-CPU scheduling

- Add RED tests for concurrent submission, valid lifecycle transitions, queue capacity, quota isolation, task cancellation/exit cleanup, and A progress while B is runnable.
- Implement bounded submit/dispatch/yield/complete transitions using the existing scheduler. A blocked or exhausted task must not corrupt or starve its peer.
- Run host scheduler, task-frame, IPC, and lifecycle regressions; checkpoint before Task 5.

## Task 5: Webpage, spreadsheet, and document capability flow

- Add RED end-to-end tests for A and B fetching distinct page/session data from an isolated local peer, parsing a bounded table, and producing same-named spreadsheet/document outputs in separate workspaces.
- Implement only the minimal structured page/table/document APIs required by this milestone, enforcing workspace and quotas at every entry point.
- Run positive and negative host tests, including wrong workspace, malformed response, quota exhaustion, and exact output readback; checkpoint before Task 6.

## Task 6: Fresh guest integration

- Add ring 3 task submissions for A and B through the SDK; no interactive terminal path.
- Build the stage ISO and isolated page peer. Run QEMU and Windows VMware separately with fresh guests and dedicated file-backed disks only; verify concurrent progress, private sessions/files, resource limits, and no screenshot/mouse path.
- Preserve failed logs, repair and rerun; record NOT RUN separately if a required hypervisor or peer is unavailable. Verify no existing VM inventory changes and hash all evidence.
- Run the complete host suite and prior M0/M1/M2.3 guest guards that remain applicable; atomically checkpoint M3.1 result and exact scope.

## Checkpoint discipline

After every independently verified sub-item, atomically update `AIOS-CHECKPOINT.md` with status, commands, log path/hash, source/build hash, coverage boundary, and the next concrete action. Never mark an unexecuted case as PASS. Once M3.1 is accepted, proceed to M3.2; do not skip M3.3 or either M4 gate before integrated acceptance.
