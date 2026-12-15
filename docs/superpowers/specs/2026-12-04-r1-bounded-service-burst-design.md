# R1 bounded service burst design

Status: candidate design. Original R1→R2 dependency and acceptance gates remain unchanged. User previously instructed the agent to continue implementation autonomously and chose inline execution.

## Evidence and aim

The retained one-vCPU buffered VMware trace has a 17,604 ns median and 24,126 ns p95 between service ingress and first-token `tick` for 15 warmed short requests. Nine intervals cross 10 kernel dispatches and five cross 5. The service loop calls `StreamServer::tick` once per iteration, then normally performs `yield`; the short request's two-token prefill returns no emission on its first tick. A previous candidate removed the two-loop batch window and flushed first tokens yet measured 20.9395× mixed/solo p95. This experiment targets the additional task rounds between a request's bounded prefill and its first token. The trace suggests this path but does not prove a root cause for the rejected candidate.

## Candidate

Add a feature-gated, bounded service burst in the existing Rust ring-3 inference service. After receiving a request, the server may run up to a fixed number of `tick` iterations without a `yield` while admitted work remains, advancing `now` for each iteration. It still scans shared request pages between steps, including cancellation, and publishes all emissions through the existing shared-page/backpressure path. The burst ends when no work remains, no progress is possible, a reply is full, or the step cap is reached; it then yields. Avoid a spin on an empty batch window and preserve the long stream's scheduled progress. The feature is off for normal source and does not change the model, f32 math, protocol, workspace authorization, KV cap, or one-vCPU/256-MiB guest allocation.

Start with the existing batch window and publication semantics; do not combine further independent policy changes. Measure whether reducing user/kernel round trips alone changes mixed latency. If a short request arrives during a pending long batch, the cap must still allow the pending batch to finish and admit the short; later arrivals remain bounded by the same cap. A pure host policy test must prove the burst continues after a non-emitting prefill tick, stops at the cap/idle/backpressure, and preserves cancellation opportunities. Guest tests must verify exact token/terminal output and no starvation before performance interpretation.

## Verification and rejection

Compile-red then green focused host tests, full offline host suite, fresh QEMU and isolated VMware n1/mixed-four serial/disk checks. Collect five warmed solo and fifteen warmed mixed short first-token samples from the same candidate/model/precision/one-vCPU allocation; audit the unchanged ≤2× p95 gate. If preliminary latency fails, retain raw evidence, reject the candidate, restore exact source/build hashes, and rerun normal host/QEMU/VMware smoke. If it passes, perform at least three independent matched solo/mixed/full-R0 repetitions plus full 21+21 and four 30-pair groups, ≥1.5× throughput, long-gap, memory, cancellation and isolation gates before any R1 PASS. Never promote instrumented/diagnostic timings to release evidence.

Only dedicated file-backed disks and isolated QEMU/VMware guests may be used; check service disk SHA/LBAs and restore the original VM inventory. Atomic checkpoint after each task. R2 stays NOT RUN until full R1 acceptance.
