# Build an AIOS desktop app that exposes a tool to the model

[English home](../README.en.md) · [中文](APP-DEVELOPMENT.md) · [Runnable example](../desktop-c/examples/reverse/main.rs)

A user asks the workbench to reverse `AIOS你好`. The app receives the text and returns `好你SOIA`. This guide follows a single read-only action, `reverse.text.v1`, from its package manifest to the tool handler.

**What works today**　You can build a signed package and verify its policy, action record and tool calls on the host. The desktop ships with two built-in sample packages, Alpha and Beta. A system maintainer must wire in a new app. Copying a package into the VM or pasting a tool directive into chat does not execute third-party code. Classic and standalone Windows inference do not load desktop apps.

## 1. Run the example

From the repository root, use Rust 1.85 or newer with the Cargo dependencies available. No model, GPU or VM is required.

```powershell
cargo run --locked --manifest-path desktop-c/Cargo.toml --example reverse
cargo test --locked --manifest-path desktop-c/Cargo.toml --example reverse
```

Expected output

```text
Simulated model: [TOOL:reverse.text.v1 AIOS你好]
Host tool: 好你SOIA
Selected action: 好你SOIA
```

A deterministic callback supplies the model response. A real Rust function handles the text. The first path uses `AgentHarness::new()` to parse the directive. The second uses `AgentHarness::interactive()` with an explicitly selected action. Tests cover empty arguments, disabled tools, corrupted records, wrong app identities and unexpected permission levels.

## 2. Define the package and provider

Copy [reverse.manifest](../desktop-c/examples/reverse/reverse.manifest) and choose your app and capability IDs.

```ini
app_id=org.example.reverse
version=1.0.0
abi_min=1
abi_max=1
capability=reverse.text.v1|text.v1|1|text.v1|1||0
```

Each `capability` line lists the ID, input schema, input version, output schema, output version, comma-separated permissions and side-effect flags. Here `||0` requests no permissions and sets no side-effect flags. Give each additional capability a separate line and a unique ID.

- The [package format](../desktop-c/src/package_format.rs) allows 240 KiB per package, eight capabilities and four permissions per capability. App, capability and schema IDs allow 32 bytes each. Permission IDs allow 16. Use lowercase ASCII letters, digits, dots, underscores and hyphens. Start and end with a letter or digit. Schema versions start at 1.
- The [guest](../desktop-c/src/arch/ring.rs) uses ABI 1 and version 1 of `text.v1` and `json.v1`. [Policy](../desktop-c/src/package_policy.rs) checks the app and capability pair, schemas, permissions and side effects. The only supported side-effect bit is `0x0001`. It still requires a grant.
- The [sample ELF provider](../desktop-c/user/app-alpha.S) reverses Unicode scalar values in valid UTF-8. This may split combining sequences and some emoji. The host function mirrors this logic. Validate inputs and check capacity before writing. This provider expects the caller to reserve at least as many output bytes as input bytes.

### Build and check a test package

Use Windows PowerShell 7.3+ and a Rust toolchain with `rust-lld.exe`. Skip the first command if the target is installed.

```powershell
rustup target add x86_64-unknown-none
./desktop-c/examples/reverse/build.ps1
```

The [script](../desktop-c/examples/reverse/build.ps1) assembles the provider, links an x86_64 ELF with [link.ld](../desktop-c/user/link.ld), signs it with [package-builder](../desktop-c/src/bin/package_builder.rs) and verifies the package, test signature, example policy and ELF. Look for `Package OK: org.example.reverse / reverse.text.v1` and `desktop-c/target/reverse-demo/org.example.reverse.aiospkg`. The host checks the ELF but runs its own handler. The script leaves boot disks untouched.

To adapt it, change the assembly source, manifest and output filename in a copy of the script. Change the IDs, grant and function in the Rust example. The builder takes `manifest.txt provider.elf private-key.hex key-id.hex output.aiospkg` in that order. The private key is 32 bytes and its ID is 16 bytes, both hex-encoded. The repository's test key is public. Use it only in an isolated fixture. Set up separate keys and a [trust store](../desktop-c/src/package_signature.rs) for deployment. Keep private keys out of Git.

## 3. Describe the action to the model

The manifest describes the provider interface. `AIOS-CAP/v1` supplies the action name, intent hints and deep link. The builder does not embed this record automatically. The trusted adapter creates it separately and reuses the capability ID as the action ID.

```rust
use aios::aios_cap::{CapAction, CapPermission, RECORD_BYTES};

let action = CapAction::new(
    "org.example.reverse", "reverse.text.v1",
    "反转文本|倒序文字", "app://org.example.reverse/main",
    CapPermission::ReadOnly,
);
let mut wire = [0u8; RECORD_BYTES];
action.encode(&mut wire);
let decoded = CapAction::decode(&wire).expect("invalid action");
```

The [codec](../desktop-c/src/aios_cap.rs) uses 192 bytes per action. Offsets are zero-based and inclusive.

| Bytes | Contents |
|---|---|
| 0–7 | ASCII magic `AIOSCAP1` |
| 8–9 | Version 1 as little-endian u16 |
| 10, 11 | Permission and one reserved byte written as zero |
| 12–43, 44–75 | Nonempty app ID and action ID, 32 bytes each |
| 76–139 | 64 bytes of intent hints, separated by vertical bars |
| 140–187 | 48-byte deep link. Navigation requires a desktop handler |
| 188–191 | FNV-1a 32-bit over the first 188 bytes, stored as little-endian u32 |

Measure text in UTF-8 bytes. Fields are zero-padded. The constructor clips at character boundaries and decoding stops at the first NUL. Reject oversized inputs and embedded NULs before encoding. Before registration check the record length, signed app identity, capability ID, permission and name collisions. The checksum detects corruption only. Reusing an existing tool name replaces the registered handler.

### Describe the tool in a model prompt

In a custom inference adapter, include only actions authorized for the current task. The example callback simulates the following contract. The system owns app identity, permissions and handler selection. The model supplies an action name and data.

```text
Use reverse.text.v1 only when the user explicitly requests text reversal.
Pass the original UTF-8 text without the instruction.
For “reverse AIOS你好”, emit [TOOL:reverse.text.v1 AIOS你好].
If the user asks for an explanation, answer directly.
```

The [text parser](../desktop-c/src/agent_harness.rs) stops at the first closing bracket and splits at the first space. Pass arguments explicitly to preserve surrounding whitespace, closing brackets or structured input. This syntax is for a controlled demo. The desktop does not run directives from model replies.

### Return a tool result

The [register function](../desktop-c/examples/reverse/main.rs) binds a decoded action to a `ToolSpec`. A handler has type `fn(&str, &mut TextBuf<512>) -> ToolOutcome`. Bind each action to a known function and treat its argument as data.

| Permission | Current desktop behavior | Integration rule |
|---|---|---|
| `ReadOnly = 0` | Neither approval nor mutation flag is set | Use `volatile_read: true` for live data |
| `Mutate = 1` | Sets `mutates_state` and updates the cache epoch after invocation | Wire writes requiring confirmation to approval and task handling |
| `Sensitive = 2` | Sets `requires_approval` and returns `NeedsApproval` before entering the handler | Revalidate task, app, arguments and grant after approval |

`Completed` returns a direct reply. `Failed` reports failure. `NeedsApproval` pauses execution. The agent loop can send an `Observation` back to the model. With `execute_selected`, the caller handles the next step. The protocol also defines `CapResponse` with a 256-byte summary, 48-byte deep link and outcome. Current handlers write to the output buffer directly. Returning an approval status alone does not create or resume a task.

## 4. Wire the provider into the desktop

These steps require a source change and a new test image. The example's grant is local to the host process.

1. **Install source.** The [bundle builder](../desktop-c/scripts/build-task-bundle.ps1), [catalog](../desktop-c/src/package_catalog.rs) and [workbench installer](../desktop-c/user/workbench.rs) use two sample slots. In an isolated build, replacing a sample also requires updating its install ID, grants and dependent tests. A third slot requires changes to catalog capacity, enumeration buffers and count checks.
2. **Authorization.** Check trust, caller identity, workspace and `PACKAGE_GRANTS` in [ring.rs](../desktop-c/src/arch/ring.rs). Grant the read-only `org.example.reverse` and `reverse.text.v1` pair. Validate the installed package through the [registry](../desktop-c/src/capability_registry.rs) and [loader](../desktop-c/src/package_loader.rs). The model must never assign its own identity or permissions.
3. **Registration.** On first use of the Apps domain, [model_ui.rs](../desktop-c/user/model_ui.rs) enumerates packages with syscall 28. It currently synthesizes `alpha.notes` or `beta.status` and its generic handler reports that nothing ran. Map each verified app and capability explicitly, check registration success and bind a dedicated handler. The desktop has 16 tool slots.
4. **Selection.** Add a narrow route such as “反转文本 AIOS你好” in [desktop_intent.rs](../desktop-c/src/desktop_intent.rs). In [local_reply.rs](../desktop-c/user/local_reply.rs), load Apps, check authorization and pass the parsed payload to `harness().execute_selected("reverse.text.v1", "AIOS你好", out)`. Keep interactive mode enabled. Chat text such as `[TOOL:...]` cannot authorize a call.
5. **Execution.** Replace the local function with the guest call below. Check the returned length and encoding. Show a success message only when the action succeeds. Restrict navigation to authorized app pages.

### Guest calling convention

See the [caller macro](../desktop-c/user/package-app-abi.inc) and [kernel dispatch](../desktop-c/src/arch/ring.rs). These registers apply to the AIOS x86_64 guest.

| Side | Contract |
|---|---|
| Caller | `int 0x80` with RAX=31. RDI points to a NUL-terminated capability ID, RSI to a 68-byte request. RDX/R8 hold input address and length, R9/R10 output address and capacity |
| Request | 32-byte input schema ID, 2-byte version, 32-byte output schema ID, 2-byte version. Zero-pad IDs and use nonzero little-endian u16 versions matching the manifest |
| Provider | At `_start`, RDI/RSI hold input address and length, RDX/RCX output address and capacity. Maximum input is 2048 bytes. Output capacity must be 1–2048 bytes |
| Return | Put bytes written in RDI, set RAX=32 and execute `int 0x80`. A negative signed result at the caller indicates failure |

## 5. Verify the integration

Run the host checks below, then follow the [desktop guide](AIOS-Desktop-C-quickstart.md) in an isolated guest. Host tests cannot establish guest installation or execution.

```powershell
cargo test --locked --manifest-path desktop-c/Cargo.toml --features host-package-builder --example reverse --test agent_harness --test package_builder_cli --test package_format --test package_policy --test package_loader --test capability_registry --test package_catalog --test package_signature
```

- Enter “查看工具” and “查看应用”. Check the names, then verify that invoking the action reaches the provider.
- Enter “反转文本 AIOS你好”. Check for `好你SOIA` and a single call. “解释什么是反转文本” should trigger no action.
- Try an unauthorized app, wrong schema version, disabled tool, insufficient output space and denied approval. Check that none causes a write or false success message.
