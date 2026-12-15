# M3.1 Task Workspaces Design

## Goal

Run two independently submitted AIOS tasks at the same time. Each task must use webpage data, spreadsheet, and document capabilities while keeping its files and browser session private. The proof must use neither screenshots nor mouse control.

## Starting point

Create a new `M31-TASK-WORKSPACES` stage from the accepted `M23-PACKAGE-SDK` source baseline. Do not modify the accepted M2.2 or M2.3 stages. Reuse the existing bounded task frame pool, ring 3 syscall boundary, signed package loader, named-file store, and the M2.2 network policy and transport code through an explicit adapter. The repository has no Git metadata, so preserve the source baseline and hashes in the stage manifest instead of making a worktree.

## Identity and authority

- The supervisor assigns a nonzero `TaskId` and `WorkspaceId`; neither value is read from request bytes.
- A bounded task directory maps each live task to exactly one workspace and a resource quota. Exited or cancelled tasks lose their capability handles and browser session access.
- An installed provider may be shared by multiple tasks. Authorization resolves the invoker's task to its workspace before any provider call. Provider requests cannot choose another workspace.
- File and network operations require both the kernel-derived task identity and the associated workspace. The existing per-workspace regions and exact network-owner policy remain the enforcement points.

## Workspace state

- Named files remain in disjoint file-backed regions. Equal paths such as `/report.json` are independent in A and B.
- Browser state is stored in bounded session slots keyed by workspace and session ID. Cookie and origin state are never process-global. Page fetch is a kernel capability using an allowed network path; tests use an isolated local peer and deterministic content.
- Spreadsheet and document providers receive the invoker's workspace context and write through its file API. They cannot access another task's files by passing a different owner field.
- Resource limits are explicit and enforced before mutation: maximum live tasks, frame pages per task, file bytes per workspace, browser sessions per workspace, and capability calls per task. Exhaustion fails without partial allocation or cross-task impact.

## Scheduling and APIs

The task coordinator accepts bounded submissions through the task SDK, owns lifecycle transitions, and schedules runnable tasks using the existing single-CPU interrupt scheduler. It does not add a terminal-first flow or a scheduled automation timer. M3.1 does not implement model policy, user approval/recovery, GUI browser rendering, screen capture, mouse input, or arbitrary package permissions; those belong to other milestones or remain outside this gate.

## Acceptance

Submit A and B before either completes. Both fetch a page from the isolated peer, use the spreadsheet and document capabilities, and write a same-named output file. Verify distinct page/session data and exact file bytes, deny cross-workspace file/session reads before storage or network I/O, and verify one task exhausting a quota does not block the peer. Run host positive and negative tests first, then fresh QEMU and Windows VMware guests with dedicated file-backed disks when available. Record NOT RUN for any unavailable environment. Never attach physical disks or alter the existing VM inventory.

## Failure handling and limits

Preserve each RED log, repair the failing case, rerun the exact case and affected regression, then checkpoint before moving on. Hash the stage source manifest, build output, guest ISO, peer image, serial logs, and dedicated virtual disks. The first gate covers two tasks on one CPU and the defined quotas; it does not prove multicore scheduling, general browser compatibility, arbitrary websites, production network grants, or real power-loss recovery.
