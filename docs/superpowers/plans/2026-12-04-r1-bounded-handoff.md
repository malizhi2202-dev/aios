# R1 bounded handoff candidate plan

## Scope

Implement the feature-gated design in `2026-12-04-r1-bounded-handoff-design.md`. The original <=2x short first-token and >=1.5x full-R0 throughput gates do not change. Use self-written Rust in the guest; no Ollama/vLLM/SGLang runtime. Keep all images isolated and file backed, and never modify the preexisting VMs.

### 1. Host scheduler rule

- Add a narrowly scoped `dispatch_preferred(task)` API to `TaskCoordinator` with tests for runnable selection, rejection of waiting/terminal/unknown tasks, and unchanged default round robin.
- Add a bounded preference counter in the R1 scheduler only. Two consecutive preferred dispatches force an ordinary round-robin dispatch; a normal dispatch resets the counter. Test the bound with a host helper rather than timing.
- Run red tests, implement, rerun focused and full offline host suite. Record hashes and logs.

### 2. Feature-gated guest handoff

- Add `r1-bounded-handoff-probe` feature and build flag. In `coordinator_yield`, after a client yield prefer the runnable service if it has work; after a service yield prefer an eligible client only when its exact reply endpoint is readable. Verify identity, workspace and generation through the IPC service. Failed sends, stale endpoints and dead clients cannot select a preferred task.
- Build n1 and mixed-four probe images and run fresh QEMU and isolated VMware functional/serial/disk checks with five warmed trials/client.
- Compare same-candidate p95. On a failure, revert the candidate, verify hashes, rerun full host and normal QEMU/VMware smoke, and checkpoint FAIL with raw evidence. No R1 acceptance claim.

### 3. Only if preliminary latency passes

- Repeat at least three matched solo/mixed-four/full-R0 guest sets and audit throughput >=1.5x, latency <=2x, memory and tail metrics.
- Run the full 21/21 QEMU and 21/21 VMware positive/negative matrices, four 30-pair interference groups, and fresh solo-relative bounds. Fix and rerun failures.
- Atomically update testing, milestones and checkpoint only after every original gate is verified. Keep R1 OPEN and R2 NOT RUN otherwise.
