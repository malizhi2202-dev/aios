# M3.3 Native Guest Workbench

**Date:** 2026-11-30  
**Status:** Approved by user on 2026-11-30  
**Scope:** M3.3 only; M3.1 and M3.2 remain accepted baselines; M4.x and integrated release acceptance remain pending.

## Goal

Provide an interactive graphical workbench that runs inside the AIOS guest. The user can enter a request in Chinese or English, or speak it through a guest-visible microphone; review its parsed intent; see a concise result or expand the task view; handle approvals and interruptions in the guest; and save output artifacts into the task's authorized workspace. VMware Workstation is the first graphical integration target.

The workbench is a client of the existing supervisor-controlled task, workspace, and approval services. It does not gain system authority, and an application or model cannot approve its own operation.

## Current baseline and constraints

- M3.1 task/workspace acceptance and M3.2 approval/recovery acceptance are complete. Their source and evidence remain immutable baselines; M3.3 starts in a new `M33-NATIVE-WORKBENCH` stage copied from the accepted M3.2 source.
- The current guest writes diagnostics to COM1. It does not yet acquire a UEFI Graphics Output Protocol framebuffer, render a GUI, receive keyboard events, or capture audio.
- M3.1's task-output service renders CSV and Markdown into caller-provided buffers. M3.3 must add a guest UI and a workspace-backed artifact path; it must not treat those buffers as a host export mechanism.
- VMware Workstation already boots the project's EFI guest. Prior VMware logs show the virtual SVGA display initialized at 1024x768. This proves a virtual display is present, not that AIOS can draw to it. The current VMware AR-6 configuration disables sound, so voice acceptance requires a separate fresh VM configuration with a virtual sound device enabled and connected.
- Keep all task state, task submission, approvals, cancellation, and artifact authorization inside the guest. Use only fresh, dedicated VMs and file-backed virtual disks. Do not pass through physical disks or modify existing VMs. No terminal-first user flow, host-side approval UI, or timer-based input loop.

## Selected approach

### 1. Guest-native graphical path

At UEFI handoff, discover the GOP mode and validate its framebuffer base, size, pixel format, stride, and dimensions. Pass a versioned, bounded display descriptor to the kernel. If no supported mode is available, fail into the existing diagnostic path and report that graphics is unavailable; do not guess a framebuffer address.

Start with a software-rendered 2D UI. VMware 3D acceleration and a host-rendered web UI are not required. The supervisor retains device access and exposes a narrow UI service to the ring-3 workbench: bounded drawing/surface operations and queued keyboard events. Ring-3 tasks do not receive port-I/O or raw device access. Input uses the VMware guest keyboard path and is converted to Unicode in the guest.

Text entry supports English and Chinese through a guest-side input method. The initial Chinese method is a bounded Pinyin composition/candidate flow; the user can inspect and edit the final text before submission. Clipboard integration and host-to-guest text injection are outside this milestone.

### 2. One trusted task and approval path

The workbench submits only text or a confirmed transcript to a supervisor-owned request entry point. A parser produces a typed intent proposal naming installed capabilities and parameters. The supervisor validates the proposal against the selected workspace, installed package schema, resource limits, and capability grants before creating a task. Parsing alone never invokes an application.

Approval prompts are rendered by the guest workbench from supervisor-owned task state. Approve, cancel, and continue-after-recovery actions are sent over a supervisor-only UI channel bound to the active guest UI session. The kernel resolves task/workspace identity; the UI cannot supply an arbitrary workspace, task identity, or approval token. Applications and the intent model cannot call that channel. Existing M3.2 rules remain authoritative: stale approvals are rejected, cancellation is terminal where permitted, and an unknown external-action outcome is shown as unresolved and is never retried automatically.

### 3. Text, voice, results, and artifacts

- Chinese and English typed requests go through the same intent and task-submission path.
- Voice capture uses a guest-visible virtual audio input. Captured samples stay in the guest and are sent to a replaceable ring-3 ASR provider. The transcript is shown for review before task submission when confidence is low or the parsed operation has side effects. ASR and parsing do not grant capabilities.
- The ASR provider contract is independent of a particular model. Full voice acceptance must use a model/runtime validated for the guest under the existing native-inference track; a host recognizer or a test fixture alone cannot satisfy the M3.3 voice gate.
- The default completed view shows the result and generated files. An explicit task-view action expands progress, approvals, and recovery state. The supervisor selects the active workspace identity for each task; the UI never merges private files or browser sessions.
- Export writes a named artifact into the selected task workspace through existing file capabilities, with quota and version checks. M3.3 does not expose host paths or write to host storage. A later guest-to-host transfer mechanism would require a separate design and authorization boundary.

## VMware feasibility and acceptance boundary

Yes: VMware Workstation can run this design as an EFI guest with its virtual SVGA display; voice additionally requires a virtual sound device connected to the guest. The remaining work is in AIOS: framebuffer discovery/rendering, keyboard input and Chinese composition, virtual audio input, and the UI/task-service boundary. VMware hosting by itself does not provide those guest drivers or prove the finished interface works.

Acceptance uses a new VMware Workstation VM with EFI, a fresh file-backed boot/service disk set, virtual SVGA at a recorded mode, guest keyboard input, and (for voice) an enabled virtual sound device. The acceptance guest renders the workbench, enters Chinese and English requests, reviews a voice transcript, submits the same task via each input route, approves/cancels from inside the guest, reboots into an M3.2 pending approval, and exports a workspace artifact. It also verifies that an untrusted task cannot approve, a foreign workspace cannot be displayed or mutated, a stale approval is refused, and an unknown side effect is not retried. QEMU may support faster iterations but cannot replace VMware acceptance.

No physical device passthrough, changes to the three existing VMware VMs, host-side task execution, network-dependent ASR, 3D graphics, production package grants, or general-purpose desktop compatibility are acceptance requirements.

## Non-goals

- A general desktop, window manager, web browser, or arbitrary host application compatibility.
- A terminal-first workflow or a UI rendered by a host process.
- Model-controlled approval, identity selection, permission elevation, or direct device access.
- Host filesystem export, clipboard sharing, network audio streaming, or real external side effects during acceptance.
- Claiming voice support from a mocked transcript, claiming VMware GUI support from UEFI boot alone, or marking an unrun QEMU/VMware gate as passed.

## Risks and proof points

1. GOP mode/framebuffer data may differ across OVMF and VMware firmware. Validate descriptors and test at least one supported mode in both; reject malformed or unsupported modes.
2. VMware keyboard events do not provide Chinese Unicode directly. The in-guest Pinyin path and candidate selection must produce stable UTF-8 request bytes and preserve edits.
3. VMware audio device models and capture support need a working guest driver. Confirm the Workstation virtual microphone path before binding the voice acceptance schedule; keep typed input independently usable.
4. The existing runtime does not yet expose a durable GUI request/approval protocol. Add narrow supervisor APIs and verify denial paths before connecting the workbench.
5. ASR weights, memory demand, and inference speed have not been validated in the current guest. Treat voice-to-task as pending until an on-guest model completes the end-to-end guest test.

## Approval gate

This approved document selects a guest-native, software-rendered workbench, a GOP framebuffer handoff, guest-side keyboard/Pinyin and audio/ASR paths, and VMware Workstation as the first GUI integration target. The next step is to write and review the stepwise implementation plan, then implement M3.3 in an isolated stage with positive and negative coverage and update the checkpoint atomically after each sub-item. No product code or M3.3 pass status has been created yet.

## References

- Broadcom VMware knowledge base, virtual display/resolution configuration: https://knowledge.broadcom.com/external/article/313896
- Broadcom VMware knowledge base, attaching an external audio device to a Workstation VM: https://knowledge.broadcom.com/external/article?legacyId=2030546
