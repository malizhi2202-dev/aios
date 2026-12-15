# R1 bounded service/reply handoff candidate

## Evidence and goal

The approved R1 release gate remains mixed-four short first-token p95 <=2x a same-source solo run, with full-R0 throughput >=1.5x. The self-written Rust guest service passes fixed-model functional tests but the latency gate fails. A feature-gated exact-endpoint wait probe passed functional tests and worsened the ratio to 13.5838x; it was reverted. Its warmed mixed-four short arrival-to-enqueue p95 was only 1,225 TSC cycles while enqueue-to-first-token p95 was 124,925 cycles. An earlier instrumented service trace found most wait at ingress-to-tick and tick-to-publication. These are diagnostic observations, not a new release gate.

## Candidate

Add an opt-in scheduler handoff path without changing the Rust inference engine or public IPC semantics. After a client yields with a submitted request or pending service work, prefer the runnable service task. After the service commits one or more reply frames and yields, prefer the runnable client owning a readable reply endpoint. If no eligible peer exists, use the existing round-robin dispatch. Bound consecutive preferred turns to two and then force one round-robin turn, so one chatty client or service cannot indefinitely exclude peers. The preference must use kernel-held task identities and exact endpoint handles; an untrusted user pointer or task-supplied identity never selects the next task. It stores no timer state.

The first candidate is feature gated and uses the existing fixed 16-token model. It must preserve workspace authorization, backpressure, cancellation, exits/faults and slot reuse. A failed send cannot trigger a reply preference. A closed or stale endpoint cannot cause a preferred dispatch. No physical disk or existing VM is touched.

## Verification

Host tests first cover preferred-runnable selection, blocked/completed/foreign rejection, two-turn bound and round-robin fallback. Build fresh opt-in Rust guests and run n1/mixed-four QEMU and isolated VMware with identical model, precision, vCPU and warm trials. If the preliminary same-source short p95 ratio fails <=2x, revert the candidate and reverify retained host plus normal guest smoke. Only if it passes, run three fresh matched repetitions, full-R0 throughput and the complete R1 functional/negative/pair matrices. No single run or host-only test can promote R1. R2 remains NOT RUN until its dependency route is explicitly settled or R1 passes.
