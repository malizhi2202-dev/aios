# M1.5 Bounded IPC Service Design

Status: approved by the user, 2026-12-03. This closes the unaccepted M1.5 prerequisite before R1 concurrent inference. The user selected a separate bounded IPC service, retaining the existing `Channel<u64>` self-test. Independent builder check found no material planning questions.

## Intent and scope

AIOS currently proves two-process isolation and a one-way `u64` channel. `AIOS-TESTING.md` explicitly leaves variable-length IPC guest acceptance open. R1 needs independent task requests and response streams without confusing queue ownership or allowing a guessed handle to bypass workspace policy. M1.5 supplies that transport primitive only. R1 scheduling, batching, KV cache, model streaming and performance gates remain separate.

The new service lives in an isolated `M15-IPC-SERVICE` stage copied from the accepted R0 source without generated images or targets. Accepted R0/M33 stages and existing VMs stay untouched. The stage has its own `dist`, build logs and disposable file-backed QEMU/VMware guests. No physical disk passthrough or scheduled automation.

## Approaches

- **Selected by user: new supervisor-owned bounded IPC service.** Keep `Channel<u64>` and its M1 tests unchanged. Add an endpoint/grant registry keyed by kernel task identity and workspace, with message storage owned by the supervisor. This separates R1 transport from legacy M1 fixture semantics and allows explicit cross-workspace grants to a shared service.
- **Extend `Channel<u64>`.** Smaller diff, but a single sender/receiver and scalar payload require breaking its accepted ABI or layering several incompatible cases onto it. Queue ownership and task restart would remain unclear.
- **Use the durable task coordinator as transport.** It already knows workspace IDs, but ordinary token/event traffic would become journal work and couple transient backpressure to approval recovery. This is outside M1.5.

## Interfaces and invariants

A no-allocator `IpcService` supports at most 8 endpoints, 8 live task identities, 4 queued messages per endpoint and 256 payload bytes per message. These are initial test limits chosen to fit the current bounded kernel; they are not a performance promise. `TaskIdentity` and `WorkspaceId` come from `TaskDirectory`, never from untrusted request bytes. A supervisor API creates an endpoint for an owner task, explicitly grants selected sender task identities/workspaces, and returns opaque 64-bit handles containing an endpoint slot and generation. The handle is an index, not authority by itself: every call rechecks live caller identity, workspace, grant and generation. A recycled slot cannot make an old handle valid. Grant tables never derive permissions from the package capability registry's app handles; the concepts remain distinct.

`send(handle, caller, workspace, bytes)` enqueues the full message or nothing. It returns distinct typed errors for denied/stale handle, closed peer, queue full and payload too long. `recv(handle, owner, workspace, destination)` returns the oldest message, its exact length and sender identity; empty queue is distinct. A short or invalid destination leaves the message queued. Queue order is FIFO per endpoint. Cross-workspace traffic is legal only with an explicit grant to that particular task/workspace; otherwise the same numeric handle cannot route any data. No message from workspace A can be read as one from B.

`close_task(identity)` revokes all its grants, closes its owned endpoints and clears queued payloads. It runs on normal exit, cancellation and supervised fault before task slot reuse. Subsequent sends to the closed endpoint return a closed/stale result; unrelated endpoints remain live. A generation change prevents ABA after endpoint recreation. The IPC state is transient; no disk writes or approval journal entry is required for a send.

Guest ABI uses dedicated syscalls in the isolated test feature. The kernel derives the caller from the running context, validates user spans with existing page-table checks, copies no more than 256 bytes through a bounded buffer and changes queue state only after a complete validated copy. User-supplied task/workspace IDs are never trusted. Creation/grant is supervisor-only, with fixture grants installed during test startup. Return codes map typed errors to stable negative values (`-13` denied, `-11` full/empty, `-90` oversize/short buffer, `-32` closed, `-14` bad pointer); logs include endpoint generation, caller identity, result and length, not payload bytes.

## Acceptance

Host red/green tests cover exact FIFO, 0/256/257-byte boundaries, queue-full atomicity, empty queue, bad sender/receiver/workspace, guessed and stale handles, explicit cross-workspace grant, short destination without dequeue, close/recreate generation, and isolation of another endpoint after task fault/cancel. A static host pointer-policy test and guest malformed-pointer calls cover overflow, unmapped and read-only spans. Run the full offline locked host suite and UEFI build after fixes.

A fresh QEMU guest exercises A→B variable-length messages and exact readback, full/empty backpressure, unauthorised and cross-workspace denial, oversized input, malformed pointer, B exit and A send-after-close; then recreates B and verifies stale handles fail while an unrelated endpoint works. Repeat on a fresh, independently named VMware guest. Preserve first failing and final serial logs, commands/exits, source/script/EFI/root/disk hashes, changed service LBAs and VM inventory. Boot/service devices are file-backed only, and any writes must stay within approved fixture ranges. A nonzero result, missing marker, unexpected disk write or leaked VM keeps M1.5 unaccepted until investigated and rerun.

M1.5 PASS does not imply R1 PASS. After acceptance, plan R1's per-task request queues, server streaming, cancellation, chunked prefill, continuous batching, bounded batch windows and KV quotas using this service. M3.3 real ASR and deferred microphone removal/recovery remain open.

## Builder decisions left open

Exact Rust file names, syscall numbers that do not collide with existing features, test fixture message bytes, and log formatting are implementation choices. The limits, authorization semantics, error categories, no-allocator property, isolation and acceptance gates above are fixed by this design.
