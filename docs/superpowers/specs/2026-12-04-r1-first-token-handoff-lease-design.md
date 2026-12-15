# R1 first-token handoff lease design

Status: feature-gated R1 performance experiment. The user retained the original R1→R2 dependency and ≤2× short first-token / ≥1.5× full-R0 throughput targets. R1 OPEN, R2 NOT RUN.

## Evidence

The retained one-vCPU VMware buffered trace put 17,604 ns median / 24,126 ns p95 between service ingress and first-token tick, usually across 5 or 10 kernel dispatches. A client-to-service shared doorbell with a two-preference budget measured 7.8825×, and a separate eight-step user-service burst measured 4.10898×; both failed the unchanged ≤2× gate. The burst's mixed short p95 57,349 ns was close to the retained normal shared-page 55,195 ns, so avoiding service yields alone did not remove mixed-load latency. The service has a two-token bounded prefill step that may produce no response, then needs another tick. The kernel round-robin scheduler otherwise rotates through all runnable clients at each yield.

## Approaches and choice

1. **Bounded client/service handoff lease (chosen experiment):** use the kernel's existing authorized shared channel mapping to pair one requesting client with the service until that client's next reply is visible or a strict hop/time budget expires. This changes which runnable task runs next while preserving one vCPU, one Rust service, the model, shared-page protocol and workload. It directly tests whether repeated unrelated task rounds dominate the short critical path. Risk: long-stream fairness and cancellations must be proven.
2. **Batch model kernels:** may improve compute cost, but the baseline trace puts far more time in dispatch residency than in the first-token tick body. Defer until kernel handoff is measured.
3. **Multiple vCPUs/workers:** changes the matched hardware allocation and accepted single-service fixture, so it cannot establish the current one-vCPU gate.

## Lease mechanism

- New opt-in benchmark feature only; normal scheduling unchanged. A lease records kernel task identity, slot, channel generation and a small remaining hop budget. Never trust request payload fields to pick an owner. Use live task-table and `SharedChannel` mapping metadata; require mapped, open, current-generation request/reply frames and current workspace before inspecting `Page::pending`.
- On a client `yield`, if its own request page has committed pending data and no live lease, claim a lease and prefer the service via `dispatch_preferred`. A service already running is never dispatched twice. If the request page is empty, stale, corrupt, closed, unmapped or not owned by that client, normal round-robin applies.
- On service `yield` with a live lease: if that client's reply page has committed pending data, prefer that exact live client and release the lease. If no reply is visible and the hop budget remains, redispatch the service for one more bounded compute step. Each such redispatch decrements the budget. At budget exhaustion, close the lease and use round-robin. This is intentionally different from the prior two-preference doorbell: it spans non-emitting prefill steps for a single authorized client, but has a hard fairness cap.
- A reply to another client does not satisfy the lease. A canceled/exited/faulted/replaced client, closed/stale channel, or service exit clears the lease before any preferred dispatch. Generation and identity checks prevent slot-reuse inheritance. No unbounded reservation is allowed. If a different client has a committed request, it remains runnable and must get a turn no later than the cap plus the ordinary scheduler round.
- Do not print serial inside warmed timings. Record lease acquisition, reply handoff, cap fallback and invalidation counters only after measured work; separately trace task dispatches in a diagnostic run if the candidate fails. No change to data IPC, FPU/CR3 switch, shared page ABI, model/f32 math, KV quota or reply publication.

## Verification

Start with pure host policy tests: authorized pending request claims exactly one lease; empty/stale/foreign mapping cannot; no-reply service yields stay within cap; correct reply returns exact owner; wrong-client reply cannot; cancellation/exit/slot reuse clear the lease; cap forces round-robin. Then feature-wire kernel and run full host suite, fresh QEMU/isolated VMware n1/n4 exact-output, long-stream ordering/gap, pressure, cancellation and disk/inventory checks. Preliminary same-source five warmed solo vs fifteen warmed mixed short p95 on one-vCPU/256-MiB VMware must satisfy ≤2×; reject and exact-restore on failure, with normal host/QEMU/VMware smoke. If preliminary pass, repeat at least three matched solo/mixed/full-R0 runs and all original 21+21, four ≥30-pair, 1/2/4/8, long-gap, memory, isolation and fault gates before R1 PASS. Every unrun gate stays NOT RUN.

Only new dedicated file-backed guests/disks, no physical passthrough or changes to preexisting VMs. Atomic checkpoint after each tested item. The kernel policy is a measured candidate, not a release optimization until the full suite passes.
