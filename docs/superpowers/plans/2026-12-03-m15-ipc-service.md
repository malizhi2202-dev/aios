# M1.5 Bounded IPC Service Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close M1.5 with an authorized, bounded variable-length IPC service in host, QEMU and isolated VMware guests, so R1 can use it as a transport prerequisite.

**Architecture:** Preserve the accepted `Channel<u64>` fixture. Add a separate no-allocator supervisor-owned endpoint service keyed by kernel task and workspace identity. Integrate a feature-gated guest ABI in an isolated stage, then prove FIFO, denial, backpressure, lifetime and disk isolation on dedicated file-backed guests.

**Tech Stack:** Rust `no_std`, x86_64 UEFI/ring-3 ELF, PowerShell, Python standard library, QEMU TCG and VMware Workstation 17.6.2.

**Spec:** `../specs/2026-12-03-m15-ipc-service-design.md`

## Global constraints

- Work only in `D:\ai\aios\M15-IPC-SERVICE`; copy accepted R0 source/tests/config/scripts/user/reference without generated `target`/`dist` or VM files. Do not edit R0/M33 or existing VMs.
- Use at most 8 endpoints, 8 live tasks, 4 messages per endpoint and 256 bytes per message. No allocator, network service, host arbitrary file access, physical disk passthrough or scheduled automation.
- Kernel derives caller identity and workspace from live supervisor state. An opaque handle never grants authority by itself; validate task/workspace grant and endpoint generation on every call.
- Preserve first failing and final host/guest logs, source/script/EFI/root/disk SHA-256, tool versions, disk LBA deltas and VM inventory in atomic checkpoint rows. A test not run remains NOT RUN.
- R1/R2 and M3.3 voice retain their own acceptance gates.

## File structure

- `src/ipc_service.rs`: endpoint slots, grants, fixed message queues, typed errors, generation and cleanup. `src/ipc.rs` remains unchanged.
- `src/arch/ring.rs`: feature-gated M1.5 syscall authorization, bounded user copy and process lifecycle hook. No payload interpretation in kernel.
- `user/ipc-init.S`, `user/ipc-child.S` (or one small Rust user ELF if needed): independent sender/receiver guest fixtures.
- `scripts/build-user-rust.ps1`, `scripts/build-task-bundle.ps1`, `Cargo.toml`: dedicated feature selection and ELF/root build without altering accepted feature paths.
- `tests/ipc_service.rs`, `tests/ipc_guest_policy.rs`: host positive and negative coverage.
- `scripts/test-m15-ipc-qemu.py`, `scripts/test-m15-ipc-vmware.ps1`: isolated two-disk guest harnesses and LBA audit.
- `dist/M15-ACCEPTANCE.md`: requirement-to-evidence audit.

## Review focus

- A guessed endpoint handle from a different workspace must not reach a queue, even if its slot/generation bits are correct; Task 1 host and Task 3 guest tests.
- A failed send (full queue, bad pointer, 257 bytes) must not enqueue partial data; Tasks 1/2/3.
- A short or unmapped receive buffer must leave the FIFO head unchanged; Tasks 1/2/3.
- Closing and reusing an endpoint slot must invalidate every old handle and zero queued bytes; Tasks 1/3.
- A fault or cancellation of B must close B-owned endpoints without closing unrelated endpoints; Tasks 2/3/4.

## Tasks

### Task 0: Isolated stage and baseline

- [x] Create `M15-IPC-SERVICE` from accepted R0 source with fresh `dist`/`target`; record a source manifest and R0 stage hash, without changing accepted stages.
- [x] Run `cargo test --offline --locked --features task-workspace-test,m33-workbench,r0-inference-test` and record exit/count/log hash. Verify existing `Channel<u64>` tests before new code.
- [x] Write the first red `tests/ipc_service.rs` import of `IpcService`; record the expected compile failure and checkpoint Task 0.

### Task 1: Host endpoint service

**Interface:** `IpcService::new()`, supervisor `create(owner_task, owner_workspace)`, `grant(handle, sender_task, sender_workspace)`, `send(handle, caller_task, caller_workspace, &[u8])`, `recv(handle, owner_task, owner_workspace, &mut [u8]) -> Result<(len, sender_task, sender_workspace), IpcError>`, `close_task(task)` and `recreate` with generation change. Exact names can be adjusted in the design-consistent implementation.

- [x] Add red tests for 0/256/257 bytes, FIFO of four, full/empty, unrelated endpoint, wrong sender/receiver/workspace, guessed/stale handle, explicit cross-workspace grant, short output preserving the head, close/recreate and zeroized cleanup.
- [x] Implement fixed arrays and checked generation/identity validation in `src/ipc_service.rs`; export from `src/lib.rs`; leave `src/ipc.rs` unchanged.
- [x] Run focused and full offline locked suites; preserve red/green logs, source/test hashes and checkpoint Task 1.

### Task 2: Guest ABI and lifecycle

**Interface:** feature-gated syscalls selected outside current use; only supervisor creates/grants fixture endpoints. Kernel copies at most 256 bytes using `copy_user_in/out`, translates typed errors to `-13/-11/-90/-32/-14`, and returns exact length/sender metadata without trusting request identities.

- [x] Write red host pointer/span policy tests and preserve first failure. The planned unsupported-syscall guest red test was replaced by a real QEMU interleaving failure before the deterministic fixture was corrected; see acceptance report.
- [x] Integrate `IpcService` in `src/arch/ring.rs`; install two-task fixture grants at start, validate full user spans before mutation and return stable codes. Hook normal exit, cancel and supervised fault before slot reuse.
- [x] Build independent ring-3 sender/receiver ELFs and root bundle; reject malformed inputs and preserve existing M1/M33 task behavior. Run focused host/UEFI builds and checkpoint Task 2.

### Task 3: QEMU normal and negative guest matrix

- [x] Run a fresh file-backed QEMU guest: A→B exact 0/1/256-byte readback, four-deep FIFO and fifth-send backpressure, empty recv, unauthorized/wrong-workspace/guessed handle, 257-byte rejection, overflow/unmapped/RX pointer denial, short receive without dequeue, B close and A send-after-close, B recreation and stale handle denial, unrelated endpoint survival.
- [x] Preserve first failure; fix root cause and rerun the failing case and related regression. Verify no unexpected serial failure marker or cross-workspace payload, then compare boot/service hashes and changed service LBAs.
- [x] Run full host and existing R0/M33 host regression, record exact coverage boundary and checkpoint Task 3. Existing R0/M33 guest images were not rebuilt in this stage.

### Task 4: VMware and integrated M1.5 acceptance

- [x] Boot one fresh independent M1.5 VMware VM with two dedicated file-backed disks. Capture pre/post inventory and stop only that VM. Run the same guest matrix and independent serial verifier.
- [x] Audit boot/service hashes and changed LBAs; record command/exit, tool versions, source/ELF/EFI/root/script/serial hashes. Investigate and rerun any failed assertion.
- [x] Review each M1.5 design/milestone condition against host/QEMU/VMware evidence. Write `dist/M15-ACCEPTANCE.md`, update `AIOS-TESTING.md` and atomically append `AIOS-CHECKPOINT.md`. Mark M1.5 PASS only if every gate is proved. R1 design/plan remains a separate next step and receives no inherited PASS.
