# R1 shared-page IPC protocol design

Status: design for a feature-gated R1-P candidate. The original R1 <=2x mixed/solo first-token and >=1.5x throughput gates remain effective; R1 overall OPEN. This document does not declare implementation or acceptance.

## Purpose and ownership

A supervisor-owned pair of 4 KiB pages serves exactly one authorized client and the shared Rust inference service. Each client gets its own pair and generation. Existing IPC remains the fallback until the candidate passes all functional, safety and performance gates. The request page is writable only by that client; the reply page only by the service. Both can read both pages. The kernel allocates, maps, revokes, clears and returns a separate two-frame lease; ordinary task leases never own those frames.

## Layout

Each page has a fixed header: generation (u64), producer tail (u32), peer head acknowledgment (u32), closed (u32), reserved zero bytes. It then holds eight fixed slots of 256 payload bytes plus a bounded length and zeroed reserved fields. Size is checked at compile time to fit one page. The request page carries client-to-service frames; the reply page carries service-to-client frames. A request producer writes request slots/tail in its writable page and reads the service's request-head acknowledgment in the reply page. The service writes its acknowledgment there. The service similarly writes reply slots/tail and reads the client's reply-head acknowledgment in the request page. No consumer writes the producer's read-only page.

Producer validates generation/closed, tail and acknowledged head distance before writing, then publishes the tail with release ordering. Consumer acquires the tail, checks distance, slot length and frame protocol, copies into its own local buffer, and publishes head acknowledgment with release ordering in its writable page. All counters use wrapping arithmetic with a maximum outstanding distance of eight. A malformed or forged counter/length closes only that client's channel with an error terminal; it never accesses outside the page or another workspace. A full ring returns backpressure without overwriting an unread slot. Empty returns an explicit empty state. The kernel never retains user pointers.

## Liveness and cancellation

The existing cooperative yield path can wait for an empty page but must use bounded attempts and observe peer death/closed generation; no unbounded polling. Cancellation uses the same per-client channel and retains exactly one terminal, with KV quota released on cancel/fault/exit. On either side exit or fault, supervisor first stops publications, revokes both PTE pairs and invalidates active TLB entries, clears pages, then releases the lease. Slot reuse increments generation and rejects old views. The shared service remains workspace 11; client workspaces remain independent and cannot access each other's pages or private prefix cache.

## Validation sequence

1. Host layout and state-machine tests: one/full/empty/wrap, oversize, generation, closed, malformed tail/head/length, independent clients, cancellation terminal and ownership cleanup. Keep red/green logs.
2. Guest two-client positive and negative QEMU plus isolated VMware: real ring-3 request/reply, hardware write-denials both directions, client/server exit/fault, stale slot reuse, backpressure, malformed counters/lengths, cancellation, disk hashes and original VM inventory.
3. Expand to 1/2/4/8 clients, four mixed long/short interference groups, independent serial verification and no cross-workspace cache hits.
4. Re-run matched same-source full-R0, solo and mixed-four performance with raw traces and at least three independent repetitions. Preserve the original <=2x first-token and >=1.5x throughput gates. Revert candidate or keep R1 OPEN if either fails.

No physical disk passthrough, existing VM mutation, scheduled timer, Ollama/vLLM/SGLang runtime dependency, or R2 acceptance is part of this candidate.