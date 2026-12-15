# R1 Scheduler Timeline Diagnostic

Status: measurement-only, opt-in, reversible. Original R1 short first-token <=2x and throughput >=1.5x remain unchanged; R1 OPEN, R2 NOT RUN.

## Question

Previous shared-path service timing shows mixed short p95 arrival-to-ingress 5,010 ns, ingress-to-tick 39,465 ns, tick compute 150 ns and sometimes tick-to-publication 15,760 ns. Separate scheduler, batch and wait candidates failed; we need to know how many task switches and which task runs during the long ingress-to-tick intervals before choosing another implementation.

## Instrumentation

A benchmark-only kernel feature stores a fixed 2048-entry ring of (TSC, from slot, to slot) at each `coordinator_yield` decision, without serial output during warmed requests. The existing service trace records ingress, tick and publication TSC; existing client trace records arrival and first token. After all tasks retire, print scheduler events once. Treat overflow as diagnostic FAIL. No scheduler, model, IPC, page or timing-gate behavior changes. Diagnostic timings are perturbed by buffering and cannot be used as release measurements.

## Verification

Build a unique mixed-four Rust shared-page guest with both service and scheduler trace features. Run fresh QEMU and isolated VMware using only file-backed disks and verify exact token output, serial structure, unchanged service-disk SHA/LBAs and original VM inventory. Independently parse monotonic trace rows, join by TSC with the 20 warmed requests, count task switches and slot residency for ingress-to-tick and tick-to-publication. Save raw and analyzed hashes and restore exact source. Then design an implementation aimed at the measured dominant segment; do not infer success or modify milestones from the instrumented run.
