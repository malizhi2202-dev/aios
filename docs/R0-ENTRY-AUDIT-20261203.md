# R0 entry audit, 2026-12-03

Status: prerequisite inventory, not an R0 implementation or acceptance result.

`AIOS-MILESTONES.md` requires a pure-Rust guest user-mode CPU reference backend with tensor operators, a small model tokenizer and loader, fixed weights/inputs checked against an independent reference, numerical tolerances, error boundaries and weight SHA-256. R1 and R2 depend on R0. The M3.3 native Workbench plan explicitly keeps real voice-to-task acceptance open until R2.

Current tree inspection:

- `M33-NATIVE-WORKBENCH` has a ring-3 ELF loader, task/workspace identity, service file store and workbench client. `src/file_store.rs` exposes owner-bound `read` and `write`; R0 must use a guest-visible, bounded model file path or an initramfs asset, never arbitrary host reads.
- The local workspace contains no `.gguf`, `.safetensors` or `tokenizer.json` model asset outside build output. A model format, license and SHA-256 therefore have not been validated. The existing package catalog `.bin` files are application metadata, not model weights.
- The x86-64 task `Context` in `src/arch/ring.rs` stores general-purpose registers and an interrupt frame. Searches of `ring.rs`, `ring.S` and user sources found no `fxsave`, `fxrstor`, `xsave` or `xrstor`. Before floating-point/SIMD inference can run concurrently in guest user mode, save/restore and isolation of that state need an explicit implementation and guest test, or the first reference kernel must avoid it. Host-only floating-point tests cannot prove this guest property.
- Existing M3.3 fixture transcription recognizes fixed samples and cannot establish real ASR accuracy or natural-speech task execution.

Decision pending: choose the first R0 model/tokenizer format. Candidate A is a small fixed-weight Transformer reference backend with explicit numeric tests before external weight adapters; candidate B starts by loading an existing model format. Neither choice changes the requirement to test in the guest and compare against an independent reference. Keep R0, R1 and R2 NOT RUN until evidence exists.
