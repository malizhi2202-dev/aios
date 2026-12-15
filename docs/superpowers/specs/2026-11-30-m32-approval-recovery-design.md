# M3.2 Approval, Recovery, and Side-Effect Safety

**Date:** 2026-11-30  
**Status:** Fresh builder-check PASS (five review rounds)  
**Scope:** M3.2 only; M3.3 and M4.x remain pending.

## Goal

Add a bounded, durable approval checkpoint to the M3.1 task/workspace prototype. A task can pause for confirmation while a peer task continues. After a cold reboot, the task must return to the same pending confirmation point. Cancellation must defeat stale approvals. File updates must reject stale workspace versions. External actions must have durable intent and receipt state, and an action whose outcome is uncertain must never be automatically invoked again.

The implementation will be a new `M32-APPROVAL-RECOVERY` project derived from the accepted M3.1 source. M3.1 files and evidence remain unchanged. Persistence and guest acceptance use only explicitly created file-backed test disks and fresh independent guests. The guest external-action adapter is a counter-based fixture; it sends no mail, places no orders, and performs no network side effects.

## Existing constraints

- M3.1 assigns one active task to each supervisor-owned workspace. Workspace IDs 11 and 22 already serve as deterministic guest fixtures.
- The existing two-sector `Journal` stores a 492-byte payload with alternating sequence numbers and CRC32. It recovers the newest valid record and fences the shared device after write or flush uncertainty.
- `FileStore` manifests already have a workspace-wide generation. They do not expose a compare-and-swap write operation.
- Current task IDs are runtime-local and are not stable across reboot. Durable recovery is keyed by the persistent workspace and workflow ID stored in its record. A cold boot constructs a new task object and allocates its ID from the new coordinator; the number may repeat because the old runtime no longer exists. No old task ID is written to disk or used as a recovery key.
- The guest is single-writer per workspace; no timer or physical disk is needed.

## Design decisions

### Durable event snapshot

Use one existing two-sector journal region per workspace. Each journal payload contains a versioned, fixed-size event history. Its 492 bytes are divided into a 48-byte header, eighteen 24-byte event slots, and twelve zero-reserved bytes. The header is, in order: schema version (`u16` little-endian, currently 1), event count (`u8`, 1..=18), flags (`u8`, currently zero), durable workflow ID (`u64` little-endian, nonzero and unique within its workspace), resume-point ID (`u32` little-endian, nonzero), and the full 32-byte SHA-256 of the exact application image. Each event slot is, in order: event kind (`u8`), resulting workflow state (`u8`), result (`i16` little-endian), reserved (`u32`, zero), reference ID (`u64` little-endian), and workspace file generation (`u64` little-endian). Unused event slots and the final twelve bytes must be all zero. An empty journal (`Journal::recover() == None`) is the only uninitialized state; every persisted snapshot has at least the first `Started` event. The outer journal sequence and CRC protect the complete snapshot. Unknown schema versions, invalid counts, non-zero reserved/unused bytes, zero IDs, invalid image identity, or invalid event sequences fail closed. The layout arithmetic is `48 + 18 × 24 + 12 = 492`.

Event kind IDs are fixed for schema version 1: `1 Started`, `2 ApprovalRequested`, `3 Approved`, `4 Cancelled`, `5 VersionConflict`, `6 FileCommitted`, `7 EffectPrepared`, `8 EffectDispatching`, `9 EffectReceipt`, and `10 Completed`. State IDs are `1 Running`, `2 AwaitingApproval`, `3 Approved`, `4 ConflictPaused`, `5 Cancelled`, `6 Completed`, `7 EffectPrepared`, `8 Dispatching`, and `9 Receipt`. `Unknown` is a derived recovery classification and is not serialized as an event. Invalid kind/state combinations, illegal transitions, mismatched workflow IDs, or non-monotonic approval references are corruption.

For schema version 1, the valid transition rules are:

- The first event is `Started/Running`, with reference and result zero. Its application image hash and first resume-point ID are fixed in the header.
- `ApprovalRequested/AwaitingApproval` may follow `Started/Running`, `FileCommitted/Running`, or `VersionConflict/ConflictPaused`. Its reference is its one-based ordinal in the event list; its generation is the reviewed workspace generation. The header's resume-point ID is set to the application-defined continuation ID at which execution must resume.
- `Approved/Approved` must follow an `ApprovalRequested/AwaitingApproval` and carry that request ordinal in its reference. Its generation must equal the requested generation.
- `Cancelled/Cancelled` may follow `Running`, `AwaitingApproval`, `Approved`, or `ConflictPaused` only while no external action is prepared; its reference is the current approval ordinal in AwaitingApproval/Approved or zero otherwise.
- `VersionConflict/ConflictPaused` may follow `Approved/Approved`; its reference is the approval ordinal it invalidates and its generation is the observed current generation.
- `FileCommitted/Running` may follow `Approved/Approved`; its reference is the approval ordinal and its generation is the new manifest generation.
- `EffectPrepared/EffectPrepared` may follow `Approved/Approved` only, only if three slots remain before append, and only if the current manifest generation still equals the approved generation; `EffectDispatching/Dispatching` must follow `EffectPrepared/EffectPrepared` and retain one free receipt slot. Both use the workflow ID as reference.
- `EffectReceipt/Receipt` must follow `EffectDispatching/Dispatching`, or be appended by explicit manual reconciliation from the derived Unknown state. It uses the workflow ID as reference and stores the result code. Receipt is the final event for a workflow that performs an external effect; the coordinator marks that workflow completed from the durable receipt without appending `Completed`.
- `Completed/Completed` may follow `Running` only for workflows that did not perform an external effect.
- No event may follow `Cancelled/Cancelled`, `Completed/Completed`, or `EffectReceipt/Receipt`. No second external effect is allowed.

Every state transition writes a complete next snapshot through the existing `Journal`; the journal's alternating sectors and CRC provide crash recovery. Events are never silently overwritten. A full eighteen-event history returns `LogFull` before changing state or invoking an adapter. The schema is bounded to one active durable workflow per workspace for this milestone. Extending or archiving the history is out of scope.

The journal remains single-writer. A write/flush error fences the store until a verified backend reset. If the journal reports an uncertain commit, no dependent transition or external call proceeds until reopening and recovery determines the durable state. File and approval stores share this backend fence; a failed write through either service blocks mutations through both until reset.

The guest ATA fixture has one long-lived file store borrowing the service disk. To use the same disk safely for approval records, the M3.2 ATA dispatcher serializes access on the existing single CPU: it checks the shared fence, takes and drops the file-store handle to release its mutable disk borrow, creates a short-lived workspace journal store over the same `WriteFixture`, completes the operation, inspects the store fence, then remounts the file store only if the shared disk is still healthy. The write fixture permits only LBA 40..43 and 64..131 for this test mode. The package service retains its existing separate authorized LBA window. No two mutable backend borrows coexist.

### Approval and cancellation

The workflow state is derived from validated events. A running workflow may request approval, becoming `AwaitingApproval`; only a matching approval token can move it to `Approved`. The token is the tuple `(workspace_id, workflow_id, one-based ApprovalRequested event ordinal)`. Workflow IDs need only be unique within a workspace; the full tuple remains stable across reboot while that request remains the latest pending request. It is a transaction handle, not a secret or a substitute for supervisor identity checks. Approving, cancelling, or superseding the request invalidates it. Duplicate approval, wrong workspace/workflow, wrong ordinal, approve-after-cancel, and transitions from a terminal state are rejected without appending an event.

The coordinator exposes a supervisor-only `restore_from_workflow(workspace, snapshot, limits)` entry point. `snapshot` can only be produced by journal recovery and has private fields, so ring 3 cannot forge it. It allocates a new task object from the current coordinator; its numeric runtime ID may equal an ID used before the cold boot and no cross-boot ID inequality is relied upon. The durable workflow ID, workspace, and approval token are separate from runtime task identity. Recovery policy is exhaustive: `AwaitingApproval` becomes non-runnable `TaskStatus::AwaitingApproval`; `Approved` becomes `Runnable` after image and resume-point validation; `Running`/`Started` becomes non-runnable `RecoveryRequired` because the record has no saved CPU registers; `ConflictPaused` remains non-runnable `ConflictPaused`; `EffectPrepared` becomes non-runnable `RecoveryRequired` and requires an explicit continuation request; `Dispatching` without a receipt derives Unknown and becomes non-runnable `RecoveryRequired`; `Cancelled`, `Completed`, and `Receipt` create no task slot. The supervisor matches both the persisted resume-point ID and the exact SHA-256 of the application image before creating a user task; otherwise recovery returns `ResumeMismatch` and no task runs. A restored pending task is allocated with its image and entry context but is not dispatched until approval. After explicit approval, the restarted application begins at its ELF entry point with the persisted resume-point ID in `r9` and an approved-continuation flag in `r8`, then dispatches through an app-defined switch to the matching continuation label. This M3.2 fixture uses a fixed continuation ID and rejects unknown IDs; it does not jump to an arbitrary persisted address.

A running task first commits `ApprovalRequested`; only after the commit succeeds does the coordinator clear it as current, set it to `AwaitingApproval`, and make another runnable task eligible. If the commit fails or is uncertain, the task is not released as though the pause were durable. `approve(task, token)` validates the trusted task-to-workspace mapping and durable record, appends `Approved`, and moves that runtime task to `Runnable`; it never dispatches a task by itself. `cancel(task)` commits `Cancelled` before freeing runtime resources and remains terminal. Cancellation is rejected after an external action has reached `EffectPrepared` or `EffectDispatching`, because hiding an in-flight/unknown side effect would be unsafe. A recovered `Dispatching` without a receipt is classified `Unknown` and reattached only as `RecoveryRequired`; it is never added to the runnable queue. Only explicit manual reconciliation can append a receipt and retire it.

After boot, the supervisor reads persistent workflow records before submitting restored tasks. It creates a new task object for the same workspace and workflow ID in `AwaitingApproval`; runtime IDs are not persisted and may numerically repeat. A record in `Cancelled`, `Completed`, or `Receipt` creates no active task. `Approved` is restored as runnable only after the same image/resume-point validation; `Running`/`Started`, `ConflictPaused`, `EffectPrepared`, and derived Unknown restore as non-runnable according to the policy above. The fixture proves A reaches the approval point, B completes in its separate workspace, and a new guest restores A as paused with the same workflow ID, token, image hash, and continuation ID. The fixture then submits the matching explicit approval decision and observes the application re-enter at that continuation; boot alone never approves it.

### Workspace file version conflict

Expose the current `FileStore` manifest generation and add `write_if_generation` / `delete_if_generation`. The expected value is the entire workspace manifest generation, so a change to any file causes a conservative conflict. A mismatch returns `Conflict` before any disk write. This deliberately avoids changing the M3.1 disk format to add per-file generations. The generation is captured in the latest `ApprovalRequested` event and rechecked by the approved write on resume. If it has changed, the write is rejected, a `VersionConflict` event records the current generation, and the workflow enters `ConflictPaused`; it must be reviewed and explicitly requested for approval again. The mismatch performs no write and does not update the generation. Tests cover a stale version, a current version, a wrong workspace, and unchanged bytes after rejection.

### External action receipts

Each workflow may contain at most one external action in schema version 1. Its idempotency key is the tuple `(workspace_id, workflow_id)`; event records store the workflow ID and the containing journal region binds the workspace ID. Persist state transitions in this order:

`Idle -> Prepared(key) -> Dispatching(key) -> Receipt(key, result)`

If recovery finds a durable `Dispatching` event without a receipt, it derives `Unknown(key)` in memory; it does not append another event. The last durable event remains `EffectDispatching`, so repeated boots derive the same classification without consuming log capacity. `Unknown` is terminal for automatic execution. Repeating a request for a recorded receipt returns the stored receipt without calling the adapter. Repeating an unknown request returns `Unknown` without calling the adapter. A receipt may be manually reconciled by a supervisor from independently verified evidence; this records an `EffectReceipt` but does not invoke the action.

`EffectPrepared` is legal only from `Approved`; an external action cannot bypass explicit confirmation. Before appending `EffectPrepared`, the service verifies the current manifest generation still equals the approved generation. A mismatch appends `VersionConflict/ConflictPaused` and returns `Conflict` without invoking the adapter. The service also requires at least three free event slots: one for Prepared, one for Dispatching, and one reserved for Receipt or manual reconciliation. The `Dispatching` checkpoint must be durably committed before the adapter is called. If that commit fails or is uncertain, the adapter is not called. Tests inject a crash after durable `Dispatching` but before adapter invocation (recovery derives Unknown, invocation count remains zero) and after adapter invocation but before receipt commit (recovery derives Unknown, count remains one). In both cases a later execution request returns Unknown and does not call the adapter. A normal completed path persists the receipt; reboot/replay returns the same receipt with no second invocation. Receipt is final, so no completion slot is needed after the action. A crash after the action but before its receipt may sacrifice availability and require manual resolution, but it cannot create an automatic duplicate. The guest adapter records invocation count and a deterministic result code only.

## State and error boundaries

- Runtime task identity is never accepted from user request bytes; the supervisor resolves the workspace and durable workflow ID.
- Foreign workspace, malformed token, invalid transition, stale generation, corrupt journal, full history, I/O failure, flush uncertainty, and `NeedsReset` are distinct fail-closed outcomes.
- Recovery never runs a pending action. It only restores workflow state and classifies incomplete dispatch as unknown.
- The prototype does not claim exactly-once delivery to arbitrary external services. It guarantees no automatic re-invocation after an ambiguous result inside the tested supervisor protocol.
- A `Prepared` action has not been invoked by protocol and may only be dispatched by an explicit continuation request. Once `Dispatching` is durable, recovery is always Unknown unless a receipt exists; the system will not infer whether the adapter was called.
- The prototype does not claim hardware power-loss durability beyond the file-backed QEMU and VMware guest evidence.
- One active durable workflow and at most one external effect per workspace are supported in schema version 1. The eighteen-event history does not compact or overwrite; a full log stops further transitions safely.

## Acceptance coverage

1. Host positive/negative tests for encoding, event replay, all approval transitions, cancellation/stale approval, event-log capacity, corrupt/unknown records, reboot recovery, and per-workspace isolation.
2. Host file-store compare-and-swap tests prove stale writes do not change content or generation and current writes commit once.
3. Host effect-adapter tests prove unapproved dispatch is rejected, a changed approved generation prevents preparation, dispatch happens only after durable intent, receipt replay does not call twice, and crash/unknown recovery never retries. Include separate fault points immediately before adapter invocation and immediately after invocation but before the receipt commit. A nearly full history must reject preparation before calling the adapter and preserve the reserved receipt slot.
4. QEMU with a newly created 4 MiB raw file disk proves A pauses, B completes, cold boot restores A at confirmation, A/B records remain isolated, conflict is rejected, and incomplete effect state becomes unknown without another fixture invocation.
5. Windows VMware runs the same workflow in a newly created guest with only its own file-backed boot and service disks. The harness checks inventory restoration, unchanged boot disk, modified sectors limited to the declared service ranges, and no physical-device VMX entries.
6. Preserve the initial failing test evidence, each fix and rerun, report hashes, explicit NOT RUN boundaries, and atomically update `AIOS-CHECKPOINT.md` after each acceptance sub-item.

## Test disk layout

The dedicated 4 MiB service disk is an ordinary file created inside the M3.2 evidence directory. Journal records occupy LBA 40..43 (two sectors per workspace). Per-workspace file regions use the existing `FileStore` layout at LBA 64..131. The package fixture region remains LBA 256..2303 where required by the inherited M3.1 workflow. The guest rejects an unmarked disk and never opens any host physical drive. The boot disk is mounted read-only for auditing.

## Alternatives considered

1. **Selected:** reuse the two-sector journal and keep eighteen events inside each checksummed payload. This reuses the proven M2.2 recovery primitive and keeps the guest disk layout small; history capacity is explicit and enforced.
2. **Not selected:** reserve a separate append-only log region per workspace. It stores more events but introduces a new disk layout, tail-recovery protocol, and additional fault surface for this bounded prototype.
3. **Rejected:** keep approvals or side-effect state only in memory. That cannot meet the cold-reboot recovery or no-duplicate acceptance gates.

The active milestone authorization permits proceeding in the current workspace. Because the storage-choice prompt received no response, implementation planning uses the recommended bounded-journal approach as the default; the plan and all on-disk effects remain limited to the new M3.2 project and its fresh file-backed guest fixtures.

## Milestone exit

M3.2 is accepted only when every milestone criterion has current host and guest evidence, including cold restart in both QEMU and Windows VMware. Successful compilation, host fixtures alone, or a deterministic simulated reboot alone do not satisfy the guest gates. QEMU and VMware evidence are reported separately; any environment not executed remains `NOT RUN`.
