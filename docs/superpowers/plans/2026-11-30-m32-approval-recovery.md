# M3.2 Approval and Recovery Implementation Plan

**Design:** [2026-11-30-m32-approval-recovery-design.md](../specs/2026-11-30-m32-approval-recovery-design.md)  
**Execution:** current agent, one testable sub-item at a time  
**Workspace:** `D:\ai\aios`; no Git metadata exists, so keep the accepted M3.1 project immutable and make a new M3.2 project directory.

## Objective and gates

Implement M3.2 in a new `M32-APPROVAL-RECOVERY` source tree derived from `M31-TASK-WORKSPACES`, leaving all earlier accepted sources and evidence in place. Meet `AIOS-MILESTONES.md` exactly: approvals, cancellation, durable event log, recovery, file version conflict, action receipts; A waits while B completes; A returns to the confirmation point after cold boot; external actions are not duplicated; unknown results are never automatically retried.

Use TDD for every behavior: add a focused test, run it and preserve the expected failing output, implement the smallest change, rerun the focused case, then run the affected regression target. Do not repeat the C3B2 acceptance or the standalone M3.1 guest acceptance. The final M3.2 integration run may rerun affected inherited regressions in the new project.

All integration artifacts live under `M32-APPROVAL-RECOVERY/dist`. QEMU and VMware use freshly created ordinary file-backed test images and newly created VMs. The harness rejects physical-drive references, modifies no existing VM, audits the read-only boot disk, and checks that service-disk changes remain in declared LBAs. Add no timer-driven scheduling or terminal-first UI; the integration exercises existing supervisor dispatch and explicit test confirmation.

After each sub-item reaches its stated evidence gate, atomically update `AIOS-CHECKPOINT.md` with its status, log path and SHA-256, artifact hashes, coverage boundaries, and exact next item before beginning that next item. Keep failures and reruns. Do not label unrun environments PASS.

## Work items

### 0. Isolated M3.2 baseline and checkpoint writer

- [ ] Create `M32-APPROVAL-RECOVERY` by copying the M31 manifest, source, tests, user sources, scripts, and docs only; exclude `target`, transient build output, and mutable M31 `dist` output. Record source file hashes so the M32 lineage is auditable.
- [ ] Add the M32 design, plan, and progress ledger under `docs/superpowers` and `.superpowers/sdd/2026-11-30-m32-approval-recovery/progress.md`.
- [ ] Preserve the independent builder-check results in `docs/superpowers/reviews/2026-11-30-m32-approval-recovery-builder-review.md`.
- [ ] Add a PowerShell checkpoint update helper that writes a same-directory temporary file, validates the proposed full file, atomically uses `[IO.File]::Replace`, and retains a unique backup. Prove it on a disposable fixture before using it on `AIOS-CHECKPOINT.md`.
- [ ] Record baseline and the first active item as `M3.2-AR-1-JOURNAL-STATE`; do not change any accepted status.

### 1. Bounded durable workflow record (RED/GREEN)

- [ ] Add `tests/approval_recovery.rs` cases first for the exact version-1 48-byte header, eighteen 24-byte events plus twelve reserved bytes, round-trip, empty journal versus persisted event_count=0, all-zero unused slots, invalid enum pairs, illegal transitions, malformed sizes, unknown schema, image/resume mismatch, event-capacity rejection, and per-workspace isolation. Preserve the initial red log.
- [ ] Implement `src/approval_recovery.rs` over the existing `workspace_store::Store`, including fixed event IDs/states, event validation, typed errors, decode-before-use, and append-without-overwrite behavior.
- [ ] Verify focused tests fail before code for the intended reasons, then pass. Run the affected `workspace_store` regression target. Record results and hashes; atomically advance the checkpoint to `M3.2-AR-2-APPROVAL-COORDINATOR`.

### 2. Approval tokens, cancellation, and reboot reattachment (RED/GREEN)

- [ ] Add coordinator tests before code for `AwaitingApproval`, stable `(workspace_id, workflow_id, request_ordinal)` token across store reconstruction, matching approval, stale/foreign/duplicate token rejection, cancellation invalidating tokens both before and after approval but before action preparation, rejection after `EffectPrepared`, cancellation persistence before resource cleanup, new task-object allocation without persisting the old runtime ID, app image/resume-point validation, peer task dispatch, exhaustive `Running`/`ConflictPaused`/`EffectPrepared`/Unknown restore policy, `RecoveryRequired` non-runnable behavior, and terminal state restoration.
- [ ] Extend `src/task_coordinator.rs` with supervisor-only `restore_from_workflow`, durable request/approve/cancel transitions, and scheduler transitions. Commit durable state before changing runnable/current/resource state. Reattach pending approval as non-runnable; start the app only after approval, at the ELF entry with persisted `resume_point_id` in `r9` and approved-continuation mode in `r8`. Reject unknown IDs without running the task.
- [ ] Test two workspaces with A pending and B complete, reconstruct storage/coordinator, reattach A as waiting, and require explicit approval before dispatch. Preserve red and green logs. Atomically advance the checkpoint to `M3.2-AR-3-FILE-CAS`.

### 3. Workspace generation compare-and-swap (RED/GREEN)

- [ ] Add focused tests first for reading the empty/current generation, successful current-version write/delete, stale write/delete rejection before backend writes, unchanged old bytes/generation, wrong workspace denial, and conservative conflict on an unrelated file update.
- [ ] Extend `src/file_store.rs` with current workspace generation and generation-checked write/delete. Add task-identity wrappers to `src/task_file_service.rs`. A conflict must occur before writing any sector.
- [ ] Add an approval-flow test proving the generation captured at request is checked after resume; stale approval/write enters `ConflictPaused`, and only a newly reviewed generation can be requested. Preserve red and regression logs. Atomically advance the checkpoint to `M3.2-AR-4-EFFECT-RECEIPTS`.

### 4. External action receipt protocol (RED/GREEN)

- [ ] Test a fake adapter with separate crash points after durable Dispatching/before invocation and after invocation/before receipt commit; also test commit failure before dispatch, normal receipt persistence, receipt replay, unknown replay, manual receipt reconciliation, unapproved-action rejection, and `(workspace_id, workflow_id)` key separation. Assert the adapter invocation count at every point.
- [ ] Implement one workspace/workflow-scoped action key, durable Prepared/Dispatching/Receipt transitions, derived Unknown after restart, and typed errors in `src/approval_recovery.rs`. `EffectPrepared` is legal only from Approved. Require three free event slots before preparation so Dispatching and the final Receipt are reserved before the adapter may be called. Receipt is the final event for effectful workflows, so no completion event follows it. Adapter invocation is permitted only after the Dispatching commit succeeds. Unknown and Receipt states never call the adapter.
- [ ] Test log full, journal write/flush uncertainty, reset fencing shared by file and approval stores, and corruption fail-closed behavior. Preserve all first-failure logs and corrected reruns. Atomically advance the checkpoint to `M3.2-AR-5-QEMU-GUEST`.

### 5. Ring 3 and QEMU cold-reboot integration (RED/GREEN)

- [ ] Add `approval-recovery-test` feature and ring 3 fixture syscalls in `src/arch/ring.rs`; extend `src/arch/ata.rs` with the exact service-disk write windows, serialized file/journal access, shared fence, and approval store mount. Extend `src/boot.rs` only for the feature-gated mount. Extend `user/init.S`, `user/child.S`, and `scripts/build-user.sh` for A pause, B completion, test approval, cancellation/conflict and deterministic adapter scenarios.
- [ ] First add and run the QEMU fixture expecting the new serial markers so the missing implementation fails visibly. Then implement and run a new script `scripts/test-approval-recovery-qemu.sh` using a new 4 MiB `.raw` service disk, existing QEMU binaries/firmware, and two distinct QEMU process starts over the same disk.
- [ ] Assert first boot persists A AwaitingApproval and B Completed; second boot creates a new A task object for the same workspace/workflow/token/image hash/resume-point, with A still non-runnable; reject a mismatched app image or unknown resume point; no automatic approval or action occurs; explicit test approval starts A at the named continuation; stale/cancelled approval and stale file generation fail; action receipts are final and stable, while ambiguous action is not called twice. Audit exact changed LBAs and cold-boot disk hash equality.
- [ ] Save serial, command, raw image baseline/final, hashes, and first failure. Atomically advance the checkpoint to `M3.2-AR-6-VMWARE-GUEST`.

### 6. Windows VMware cold-reboot integration (RED/GREEN)

- [ ] Create `scripts/test-approval-recovery-vmware.ps1` from the M31 harness pattern but with unique run directory, boot image, service VMDK file, and VMX. Start and stop only this VM twice against the same service disk. Do not attach any physical disk or alter an existing VM.
- [ ] Check ordered guest markers for approval pause/recovery, B completion, explicit approval, file conflict, receipt, Unknown no-retry; audit boot-disk hash, allowed service LBAs, initial/final service hashes, VMX device declarations, and before/after running-VM inventory.
- [ ] Preserve all failures and reruns. Record QEMU and VMware separately and leave any unavailable/failing coverage explicit. Atomically advance the checkpoint to `M3.2-AR-7-ACCEPTANCE` only after actual guest evidence passes.

### 7. M3.2 acceptance report and documentation

- [ ] Run the affected focused tests and the full new-project host suite once as integration regression; run UEFI build/check and ISO verification on the M32 build; verify evidence hashes from disk.
- [ ] Write `M32-APPROVAL-RECOVERY/dist/M3.2-ACCEPTANCE.md` with per-gate results, exact commands, host/QEMU/VMware log hashes, service/boot disk hashes, authorized disk ranges, failure history, limits and NOT RUN boundaries.
- [ ] Update the M3.2 row in `AIOS-CHECKPOINT.md` atomically to PASS only if every listed M3.2 gate is evidenced. Update `AIOS-TESTING.md` without changing prior statuses. Verify M31, M2.2 and M2.3 accepted evidence remains byte-identical.
- [ ] Complete code review of the M3.2 diff, resolve all actionable findings, then run the verification skill's final exact commands. Do not run or claim M3.3/M4.x work under this plan.

## Commands and environment

- Host Rust: `.toolchain/cargo/bin/cargo.exe test --locked --test <target> <focused-filter>` with `CARGO_HOME=D:\ai\aios\.toolchain\cargo` and `RUSTUP_HOME=D:\ai\aios\.toolchain\rustup`.
- Final new-project host regression: `.toolchain/cargo/bin/cargo.exe test --locked` in `M32-APPROVAL-RECOVERY`.
- Guest UEFI: existing `scripts/build-user.sh`, `scripts/build-package-fixtures.sh`, and `scripts/build-iso.sh` with `AIOS_FEATURES=uefi,approval-recovery-test` and the bundled MSYS2 toolchain. Use existing scripts only after verifying they write exclusively inside M32 `dist`/`target`.
- QEMU: `.toolchain/msys64/ucrt64/bin/qemu-system-x86_64.exe` via the M32 QEMU harness. Each start uses a fresh output log and the same new M32 file-backed service disk for cold-reboot phases.
- VMware: `D:\soft\vm\vmrun.exe` via the M32-only PowerShell harness. Any missing guest marker is a failure; harness cleanup may stop only its exact VMX path.

## Review points

- Confirm the serialized record is exactly 492 bytes and all unused bytes validate as zero.
- Confirm all user identities resolve through trusted coordinator state; ring 3 supplies neither workspace nor runtime task identity.
- Confirm durable log commits precede scheduler transitions and side-effect invocation.
- Confirm a fence on either service blocks writes through both over the shared backend.
- Confirm every guest script creates a new file-backed disk and VM and restores the prior VM inventory.
