# M3.2 design builder-check record

**Design:** `docs/superpowers/specs/2026-11-30-m32-approval-recovery-design.md`  
**Date:** 2026-11-30  
**Result:** PASS after five independent review rounds  
**Tests:** NOT RUN; design review only.

## Review changes

1. Round 1 required concrete task reattachment, persisted approval-token identity, exact event encoding, deterministic Unknown recovery, action-count limits, and pre/post-invocation crash coverage.
2. Round 2 required approval before any external action, a workspace-scoped effect key, and reserved event capacity for Dispatching and Receipt.
3. Round 3 required a persisted application continuation point and defined receipt finality to avoid a missing completion slot.
4. Round 4 required nonempty persisted snapshots and exhaustive cold-reboot behavior for Running, ConflictPaused, EffectPrepared, Dispatching/Unknown, and terminal states.
5. Round 5 verified that empty journal means uninitialized, persisted event counts are 1..=18, all restore states are defined, a pending task is non-runnable until explicit approval, and the continuation ID/image hash gate the app re-entry. It found no remaining blockers.

## Final contract confirmed

- Payload: 48-byte header + eighteen 24-byte event slots + twelve reserved bytes = 492 bytes.
- Effect preparation is permitted only after approval and only when three event slots remain; the receipt is final.
- Idempotency identity is `(workspace_id, workflow_id)`.
- Pending approval restores as non-runnable; unknown dispatch never retries; other state restores fail closed as specified.
- The guest storage plan uses LBAs 40..43 and 64..131 on a fresh file-backed test disk; no physical device is used.
