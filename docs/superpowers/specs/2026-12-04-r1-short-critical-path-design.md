# R1 Short Critical Path Design

Status: reversible R1-P candidate against unchanged <=2x same-source solo short first-token p95 and >=1.5x matched full-R0 throughput. R1 OPEN and R2 NOT RUN.

## Measured cause to target

The buffered mixed-four diagnostic joined 592 kernel dispatches with 20 warmed requests. Nine of fifteen short requests had 10 dispatches from service ingress to first-token tick, five had 5, one had 0; a 10-dispatch interval gave all five runnable slots two turns. Three short requests had 9.7–12.6 microseconds from tick end to reply publication with no kernel dispatch. Current `StreamServer::tick` always waits two service-loop counts if active clients are fewer than the hard capacity of eight, even when a known short request is admitted. The service also holds replies until the current batch drains. These are observed control-flow candidates, not proof of exclusive causality.

## Candidate implementation

Use a benchmark-only `r1-short-critical-path` feature. On an admitted short request (prompt <=3 tokens and output <=2 tokens), close the next batch window without the fixed two-loop grace; keep the normal two-loop window for long-only work. Preserve existing one-step-per-client batch mask, oldest-short reservation, global KV quota and fallback. After any first-token `Emission`, publish the accumulated responses immediately, then yield so its owning client can observe the token; do not wait for unrelated long compute. Continue ordinary batching for non-first-token events. The feature is opt-in and disabled for normal builds and the matched full-R0 reference. No kernel, page protocol, model math, workspace authorization or permission change.

## Verification

Host TDD must prove short presence bypasses the window while long-only work keeps it, and that the first-token flush policy triggers only when an actual first-token response is buffered. Build fresh solo/mixed-four Rust R1 and full-R0 images from the same source, using one-vCPU/256-MiB QEMU and isolated VMware. Verify exact outputs, disk/inventory integrity and independent serial audits. If preliminary mixed/solo p95 >2x or throughput <1.5x, reject and exact-restore source, then rerun normal host/QEMU/VMware smoke. If preliminary passes, require two additional matched repetitions plus full 21+21 functional/negative matrix, 1/2/4/8 clients and four 30-pair interference groups before R1 acceptance.
