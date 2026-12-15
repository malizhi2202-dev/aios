# R1 shared-page communication feasibility audit

**Status: architecture audit only. No implementation or acceptance claim.** The original R1 mixed-four short first-token p95 <=2x same-source solo gate remains FAIL; R1 overall OPEN. The proposal to permit isolated R2 correctness work is separately pending review.

## Why investigate

Fresh retained-source mixed-four R1 p95 was 55,846 ns versus solo 5,320 ns (10.497x), while matched full-R0 throughput was 2.113x. Earlier buffered trace located much of the delay between ingress and service tick and between tick and reply publication; two scheduler probes failed to meet <=2x. A shared-page request/reply path might reduce kernel IPC copies and traps, but these measurements do not prove it can meet the gate. It requires a real design and benchmark, not a release threshold change.

## Current memory boundary

`src/arch/ring.rs::elf_process_inner` creates one user page table per task, backed by a `TaskLease`. Each ELF segment and stack frame is allocated from that task's lease. `user_physical` accepts only mapped user pages and enforces write permission. `TaskPool::release` makes a lease's frames reusable after the task no longer uses them. R1 retirement switches CR3 then releases the exiting task's lease. The loader has no shared-frame ownership or reference count.

Mapping a server-owned frame into a client without new lifetime tracking would be unsafe: if the server exits first, its lease can be released while the client still maps that frame. A replacement task could then reuse memory still visible to the client. Conversely, mapping a client-owned request page into the server has the same issue when the client exits first. This must be solved before any shared-page probe.

## Required design boundaries for a candidate

- A separate supervisor-owned frame lease or refcounted shared-frame object with a generation-tagged handle. Never count a frame twice in `TaskPool` leases.
- Per-client request and reply pages, mapped only into that client and the authorized shared Rust service. Request producer writes, reply producer writes, and reader permissions must be explicit; no cross-workspace mapping or private-prefix leakage.
- On either task's exit/fault/cancel, revoke mappings in both page tables, invalidate stale TLB entries before reusing the physical frame, clear data, and only then release its shared lease. Slot reuse must reject old handles.
- Bounded ring indices and payload lengths with acquire/release ordering, backpressure and no lost wake. A client must not spin indefinitely or bypass the existing cancellation and error terminal semantics. No user pointer may be retained by the kernel.
- A host state-machine proof and guest negatives for stale handles, wrong workspace, oversize frames, full/empty rings, producer exit, consumer exit, fault and slot reuse before any performance claim.
- Fresh matched same-source n1/mixed-four/full-R0 QEMU and isolated VMware tests. Retain exact original <=2x and >=1.5x gates; repeat independently if a preliminary run passes.

## Decision

Do not map a shared frame yet. The needed lifetime and revocation subsystem is a material M1.5 memory/IPC extension, not a local R1 scheduling tweak. Continue R1-P design under the original gate; keep the current bounded IPC path as the working implementation. No existing VM or physical disk is changed by this audit.
