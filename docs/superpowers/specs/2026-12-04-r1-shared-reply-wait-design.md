# R1 Shared Reply Wait Design

Status: reversible feature-gated R1-P experiment; original <=2x same-source solo latency and >=1.5x matched full-R0 throughput gates unchanged. R1 OPEN, R2 NOT RUN.

## Current behavior and evidence

Each ring-3 client polls its shared reply page; on empty it calls yield, remains runnable and is repeatedly scheduled. The service also yields between work steps. An instrumented shared-path run measured short-request p95 ingress-to-tick 39,465 ns versus 150 ns tick computation. Kernel preferred handoff (7.8825x) and no-token batch continuation (15.167x) failed the unchanged 2x gate and were removed. This suggests removing idle clients from the runnable set, subject to direct guest proof.

## Candidate

Add an opt-in benchmark-only shared-reply wait syscall. After an empty reply read, a client asks the kernel to atomically recheck the page and block on its own generation-tagged reply handle. The kernel derives slot, task identity, workspace and handle from State; validates both channel sides, mapped physical frames, current generation and open pages; if a reply is already readable it returns Ready without blocking; if the server is alive and another runnable task exists it calls the existing TaskCoordinator::block_on_ipc. No user payload selects a peer. At every server yield, the kernel scans only current mapped reply pages, wakes exactly clients with readable replies via TaskCoordinator::wake_ipc, then dispatches ordinary round robin. When the server exits/faults or its channel closes, wake waiters so clients can observe closure; on slot reuse the new handle/generation must not match an old waiter. No timer, new scheduler, physical disk or external inference process is added.

## Safety and liveness

The readiness check and transition to WaitingIpc happen inside one kernel syscall on a single CPU, avoiding a lost wakeup. The server must remain runnable, otherwise block returns Retry. A write to a shared reply page occurs in user mode, so the server yield is the wake point; a reply present before the wait syscall returns Ready. Client retries on Ready/Retry and reads again. Server exit wakes all clients before runnable dispatch; clients then observe closed mapping/protocol rather than spin forever. Exact page/handle generation and workspace are enforced. The feature is limited to R1 benchmark guests, leaving normal code unchanged.

## Test gate

TDD pure predicate tests: empty/open/current pair blocks; readable pair returns Ready; stale, closed, foreign, unmapped or server-dead refuses blocking; old generation never wakes replacement. Then QEMU n1/n4 and isolated VMware n1/n4 functional/negative probes, including server fault, slot reuse, pressure and cancellation. Preliminary matched solo/mixed-four/full-R0 performance must meet original gates. If preliminary latency >2x or throughput <1.5x, preserve hashes/logs and restore exact source, then run normal host/QEMU/VMware smoke. If it passes, run two more matched repetitions, full 21+21 and four 30-pair groups before R1 acceptance.
