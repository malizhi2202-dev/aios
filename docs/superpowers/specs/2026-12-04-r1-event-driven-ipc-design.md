# R1 event-driven IPC wait design

Status: implementation design for the existing R1 Rust service. The original mixed-four short first-token p95 <=2x solo and throughput >=1.5x full-R0 gates remain unchanged. R1 release remains OPEN until both pass. This design does not authorize an R2 dependency change.

## Problem and evidence

The single-CPU task coordinator schedules every `Runnable` task round-robin. R1 clients repeatedly call nonblocking IPC receive on an empty reply queue and then syscall 92 (`yield`); the server does the same on its ingress endpoint. An empty-waiting client therefore consumes scheduler turns until its reply arrives. Buffered service tracing localized much of warmed mixed-short first-token time to ingress-to-service and service-to-publication waits. Local ingress-drain, receive-skip, batch-window, early-flush and four-vCPU experiments all failed the original <=2x ratio. Event-triggered two-client interference and 21+21 functional cases pass on the retained source. The next candidate should remove empty-waiting clients from the runnable set rather than change token math or relax the gate.

## Alternatives considered

1. Continue round-robin polling with a priority hint or direct handoff on send. This is smaller but leaves all empty-waiting clients runnable; a targeted handoff may improve one client while delaying others.
2. **Chosen: bounded, event-driven IPC readiness wait.** A task waits on one exact endpoint handle only after checking that its queue is empty. A successful send wakes that endpoint owner. This removes idle clients from the runnable set while keeping the existing nonblocking send/receive ABI and bounded queues.
3. Interrupt/timer-driven polling. This adds a timing policy and still spends CPU on empty queues; it conflicts with the goal's no-timer direction.

## ABI and state

- Add syscall 127, `IPC_WAIT_READABLE(handle)`, for a task that owns the endpoint. It checks the full handle generation, owner identity and workspace in the kernel. If a message is already queued, return 0 immediately. If the endpoint is stale/closed, return -32; if access is denied, return -13. If empty and at least one other task can run, transition the caller from `Running` to `WaitingIpc(handle)` and dispatch the next task. On a successful send or atomic batch send to that exact handle, return the waiter to `Runnable` and make its paused syscall return 0. A wait that would leave no runnable task returns -11 without blocking.
- Keep IPC `send`/`recv` and their existing -11 behavior unchanged. The wait syscall rechecks queue state atomically after the empty receive, closing the lost-wakeup race. No user buffer pointer is retained across a wait.
- Extend `TaskCoordinator` with a waiting status and exact-handle field; preserve existing task-summary status numbers and assign a new value for WaitingIpc. `dispatch_next` skips waiting tasks. Wake only the handle owner, with one wake per wait. A cancelled or exited task cannot be resurrected by a late send.
- On endpoint close or generation change, wake an affected exact-handle waiter with -32. On R1 service exit/fault, wake all reply waiters with -32; a client exit does not spuriously close another client's live wait. Client loops handle this error by following their existing closed-service/terminal path; no unbounded sleep or stale-handle reuse. A `send_batch` wakes recipients only after its existing all-or-nothing validation and commit succeed.
- The first performance probe may enable client waits only; the server can continue nonblocking ingress polling while active work exists. A later server wait requires an explicit `StreamServer::has_work()` check so it never sleeps with active prefill/decode, retries or pending replies. No timer or physical-device passthrough is introduced.

## Security and fairness

The kernel derives the caller task and workspace from its task context; a guest cannot wait on another workspace's endpoint or forge a task identity. The handle includes its generation, so a recreated endpoint cannot wake a stale waiter. Existing queue depth 4, 256-byte message cap, global 16 endpoints, nine live identities and KV caps remain unchanged. Wake-up only changes a waiting task to runnable; the existing round-robin dispatcher chooses among runnable tasks, so the first version adds no unbounded priority lane. Service-side cancellation stays nonblocking and bounded by at most one current batch before its control frame is read.

## Verification and decision gate

1. Host red/green tests: empty wait blocks exactly the owner; send and atomic batch send wake exactly once; send failure does not wake; prequeued message returns immediately; bad workspace/stale generation are rejected; close/reuse/exit/fault wake with -32; cancel after wake cannot revive; last-runnable guard returns -11; no lost wake between receive and wait.
2. Feature-gated guest probe: fresh dedicated file-backed QEMU and isolated VMware n1 and mixed-four fixed-model runs, same model/f32/one-vCPU/256-MiB and five warmed trials per client. Compare same-source short first-token p95 to the unchanged <=2x limit. One failure is enough to reject/revert this candidate; a passing run requires at least three independent repeats and matched full-R0 throughput >=1.5x before performance acceptance.
3. If promising, run current-source 21/21 QEMU and 21/21 VMware positive/negative matrices, including queue pressure, cancellation in prefill/decode/full queues, exits, faults, slot reuse and foreign workspace. Rerun four cold/prewarm prefill/decode groups with 30/30 valid overlaps, solo baselines, memory/cleanup, disk hashes/LBAs and original VM inventory. A failure triggers fix and repeat of affected gates; no partial result becomes R1 PASS.
4. Rejection path: remove feature-gated kernel/guest changes, verify exact retained-source hashes where possible, run host suite and normal QEMU/VMware smoke, and append failure evidence to `AIOS-CHECKPOINT.md`. Real model adapters and speech remain R2 work.

The user has already authorized autonomous continuation of the approved R1 implementation. This design records a bounded optimization within R1; it does not change the release condition or claim that it will pass.
