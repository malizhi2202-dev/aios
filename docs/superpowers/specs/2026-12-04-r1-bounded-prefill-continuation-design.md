# R1 Bounded Prefill Continuation Design

Status: reversible R1-P experiment. The unchanged release target remains mixed-four short first-token p95 <=2x same-source solo and matched full-R0 throughput >=1.5x. R1 stays OPEN and R2 NOT RUN until all original gates pass.

## Observation

The Rust ring-3 shared service receives one request and calls `StreamServer::tick` each loop. `tick` performs at most one service step per client in a bounded batch. When prefill produces no token, the guest currently calls yield even while the batch is incomplete. The retained diagnostic measured 39,465 ns p95 between ingress and tick, while tick computation p95 was 150 ns. This is suggestive, not causal proof. Previous priority and kernel handoff candidates failed the <=2x gate.

## Candidate

A benchmark-only `r1-bounded-prefill-continuation` feature lets the service continue its current batch when `tick` returns no emission and `batch_active()` is true. It does not change admission, cache, token order, model math, workspace authorization, shared-page protocol, or task scheduling. The batch mask is bounded to eight clients and each client receives at most one step before the batch closes. If there is a pending reply to publish, existing flush behavior remains. When the batch closes or there is no work, the service yields as before. The feature is off for all normal and production builds.

## Verification and rejection

First write a host policy test for the continue/yield decision, including empty batch, no-token active batch, pending-reply cap and produced-token active batch. Then feature-wire the guest, run host suite and fresh QEMU n1/n4 and isolated VMware n1/n4 on unique file-backed disks. Measure matched warmed solo and mixed-four latency and full-R0 throughput, with independent serial audits and unchanged disk/inventory checks. Reject and restore exact source hashes after any preliminary >2x latency or <1.5x throughput. Only after an initial pass run two more matched repetitions, 21+21 negative/functional matrix and four 30-pair groups. No unrun gate may be marked PASS.
