# M2.3 Package and SDK Implementation Plan

> For agentic workers: REQUIRED SUB-SKILL: Use superpowers:executing-plans for native execution, or superpowers:subagent-driven-development if the user selects that method. Each task uses checkbox steps and ends with a testable result.

**Goal:** Install two independently signed AIOS applications from a read-only ISO into a system-owned file-backed package region, discover and call their ring 3 capabilities, reject incompatible packages, and revoke a package's capability after uninstall.

**Architecture:** Create a separately versioned M23-PACKAGE-SDK stage based on the accepted M22-FS-C4 baseline without changing M22-FS-C4. Add a canonical .aiospkg parser, P-256 verifier, two-bank streaming PackageStore, capability policy/registry, guest installer that reads a read-only ISO source, and a bounded ring 3 invocation ABI for a validated installed ELF. The application package region is separate from each task workspace.

**Tech Stack:** Rust 1.85, no_std x86_64 UEFI core, cached p256 0.13.2 with ECDSA/SHA-256, host-side Rust package builder, existing ELF64 parser, QEMU and Windows VMware with fresh guests and file-backed VMDKs.

**Spec:** docs/superpowers/specs/2026-11-29-m23-package-sdk-design.md

## Global Constraints

- Use a new M23-PACKAGE-SDK stage; do not edit accepted M22-FS-C4 source or evidence.
- Use a fresh 4 MiB file-backed VMDK and a 2,048-sector package region beginning at LBA 256; do not attach physical disks or touch existing VMs.
- Keep the package region system-owned and separate from per-task workspaces.
- Maximum package size is 240 KiB; the acceptance fixture has two packages.
- Ring 3 install chunks are at most 2 KiB; package publication is atomic across interrupted writes and flush failures.
- Package signatures use canonical P-256 ECDSA/SHA-256; private test key remains host-only, and no signature stub may pass.
- Package declarations request permissions; only trusted system policy grants them. Guest acceptance uses an explicit test-only allowlist.
- No scheduled timer, network package fetch, terminal-first installation flow, or production-grant claim.
- Record NOT RUN when QEMU firmware or another gate is unavailable. Never convert an unrun case to PASS.

## Review Focus

- Truncated, oversized, trailing, or integer-overflow package lengths: parser rejects before storage access.
- Unknown key, altered manifest/ELF hash, invalid or non-canonical signature: install rejects and active generation remains discoverable.
- Missing, repeated, out-of-order, or retried chunks and interrupted flush: no partial package becomes discoverable.
- Unknown schema, caller identity, permission, or side-effect grant: capability invocation fails before entering the provider.
- Stale handles, uninstall, cold restart, and app-ID reuse: removed package cannot be invoked; unrelated app remains available.

---

### Task 1: Isolated M2.3 Stage and Canonical Package Parser

**Files:**
- Create: M23-PACKAGE-SDK/ from the accepted M22-FS-C4 source baseline only; exclude old dist and target output.
- Modify: M23-PACKAGE-SDK/Cargo.toml and src/lib.rs.
- Create: M23-PACKAGE-SDK/src/package_format.rs.
- Test: M23-PACKAGE-SDK/tests/package_format.rs and tests/package_fixtures.rs.

**Interfaces:**
- Consumes: M22-FS-C4 block, boot, and ELF interfaces copied into the new stage.
- Produces: MAX_PACKAGE_BYTES = 245760, MAX_CAPABILITIES = 8, PackageView::parse(bytes: &[u8]) -> Result<PackageView<'_>, PackageError>, borrowed fields for app ID, app version, ABI range, schemas, permissions, ELF bytes/hash, key ID, and signature.

- [x] Step 1: Add failing parser tests for a valid canonical package, bad magic, unsupported format, truncation, oversized length, offset overflow, trailing bytes, invalid app/capability IDs, duplicate capability IDs, invalid schema metadata, and invalid ELF bounds.
- [x] Step 2: Run cargo test --offline --locked --test package_format and preserve the expected RED log.
- [x] Step 3: Implement the fixed-width canonical parser with checked arithmetic and no allocation.
- [x] Step 4: Run the focused suite and cargo test --offline --locked; preserve logs and hashes.
- [x] Step 5: Record parser API, limits, tests, coverage boundary, and next action in the checkpoint.

### Task 2: P-256 Signature Verification and Host Package Builder

**Files:**
- Create: M23-PACKAGE-SDK/src/package_signature.rs.
- Create: M23-PACKAGE-SDK/src/package_builder.rs as the host-only builder API shared by tests and the CLI.
- Create: M23-PACKAGE-SDK/src/bin/package_builder.rs.
- Modify: M23-PACKAGE-SDK/Cargo.toml and Cargo.lock with exact cached versions.
- Test: M23-PACKAGE-SDK/tests/package_signature.rs, tests/package_builder_cli.rs, tests/fixtures/test-signing-key.hex, and host builder fixture tests.

**Interfaces:**
- Consumes: PackageView from Task 1.
- Produces: TrustStore::verify(package: &PackageView) -> Result<(), SignatureError>; host builder accepts a source manifest plus ELF and emits one canonical signed .aiospkg.

- [x] Step 1: Add failing tests for valid test key, wrong key ID, altered manifest, altered ELF, invalid r/s, non-canonical high-S signature, and unsupported signature encoding.
- [x] Step 2: Run cargo test --offline --locked --test package_signature and retain RED.
- [x] Step 3: Add pinned p256 = 0.13.2 with only no_std ECDSA/SHA-256 features; implement canonical raw signature verification against a pinned test public key.
- [x] Step 4: Add the host builder using the fixture private key stored outside the guest ISO and package files.
- [x] Step 4a: Run a CLI fixture test that reads a source manifest, ELF and host-only test key, writes one package, then verifies its signature.
- [x] Step 5: Run focused tests, cargo test --offline --locked --features host-package-builder, and cargo check --offline --locked --target x86_64-unknown-uefi --features uefi,package-store-test; record each result separately.
- [x] Step 6: Record dependency/source/key-ID hashes; keep the test private key host-only. No guest image exists in Task 2, so verify its absence from the ISO in Task 5.

### Task 3: Streaming Two-Bank PackageStore

**Files:**
- Create: M23-PACKAGE-SDK/src/package_store.rs.
- Modify: M23-PACKAGE-SDK/src/lib.rs and package storage integration module.
- Test: M23-PACKAGE-SDK/tests/package_store.rs and tests/package_store_faults.rs.

**Interfaces:**
- Consumes: BlockWrite, PackageView, TrustStore, AppId.
- Produces: PackageStore::new(device, installer: TaskIdentity, scratch: &mut [u8; MAX_PACKAGE_BYTES]); begin_install(caller: TaskIdentity, app_id: AppId, total_len: u32) -> Result<InstallToken, StoreError>; write_chunk(caller, token, offset: u32, bytes: &[u8]) -> Result<(), StoreError>; commit_install(caller, token, verifier: &TrustStore, policy: &impl PackageInstallPolicy) -> Result<u64, StoreError>; abort_install(caller, token); uninstall(caller, app_id) -> Result<u64, StoreError>; list_installed(caller) -> Result<InstalledPackages, StoreError>; open_installed(caller, app_id) -> Result<PackageView<'_>, StoreError>. The fixed scratch buffer is supplied by the caller so no_std verification never puts a 240 KiB object on the kernel stack or requires a global allocator.

- [x] Step 1: Add failing tests for trusted installer only, two packages at the 240 KiB bound, 2 KiB chunk limit, sequential offsets, duplicate/skipped/overlapping chunks, app-ID mismatch, and no discoverability before commit.
- [x] Step 1a: Include an incremental-install case: commit package A, install package B through the other bank, and prove both remain discoverable and callable; replacing or uninstalling one package must retain the other.
- [x] Step 2: Run focused tests and preserve RED.
- [x] Step 3: Implement package writes to the inactive bank while the active bank/catalogue remains authoritative; copy forward every still-installed package before applying install/uninstall changes, and keep staging data unpublished.
- [x] Step 4: Add write rejection, flush failure, interrupted transfer, interrupted commit, full-bank, replacement, and restart recovery fault tests.
- [x] Step 5: Run focused fault tests and the complete host suite; verify old generation stays valid until the final catalogue commit and uncertain commits fence the store.
- [x] Step 6: Record exact bank/sector bounds and changed-file hashes in the checkpoint.

### Task 4: Capability Manifest, Policy, and Revocation

**Files:**
- Create: M23-PACKAGE-SDK/src/capability_registry.rs and src/package_policy.rs.
- Modify: M23-PACKAGE-SDK/src/package_store.rs so a checksummed but malformed latest catalogue fails closed while a torn, unchecksummed target can recover the previous generation.
- Test: M23-PACKAGE-SDK/tests/capability_registry.rs, tests/package_policy.rs, and tests/support/package_sdk.rs.

**Interfaces:**
- Consumes: verified package metadata and committed package generations.
- Produces: PackagePolicy with bounded ABI/schema/grant allowlists and PackageInstallPolicy integration; CapabilityRegistry::discover(store, verifier, policy) -> Result<Self, RegistryError>; bind_app_task(app_id, task) for the M2.3 single task per app; resolve(caller: TaskIdentity, capability_id, input_schema, version) -> Result<CapabilityHandle, RegistryError>; validate_handle(handle, caller); revoke_app(app_id, generation) -> Result<(), RegistryError>.

- [x] Step 1: Add failing tests for two unique app registrations, duplicate app/capability IDs, schema mismatch, unsupported ABI, denied permission, allowed test permission, side-effect denial, cross-task caller, stale generation, and uninstall revocation.
- [x] Step 2: Run focused registry/policy tests and preserve RED.
- [x] Step 3: Implement declaration discovery and bind grants only from trusted system policy; package declarations never self-grant.
- [x] Step 4: Implement generation-bound handles and revoke before any post-uninstall invocation can enter a provider.
- [x] Step 5: Run focused tests and full host regression; verify removal of one package leaves the other registered.

### Task 5: Guest Installer from Read-Only ISO

**Files:**
- Modify: M23-PACKAGE-SDK/src/boot_bundle.rs, src/arch/ata.rs, src/arch/ring.rs, src/boot.rs, and user/init.S.
- Create: M23-PACKAGE-SDK/user/package-installer.inc and scripts/build-package-fixtures.sh.
- Test: guest package-service host mappings and fresh-guest harness assertions.

**Interfaces:**
- Consumes: PackageStore install API, read-only package catalog in the boot ISO, trusted system installer task identity.
- Produces: test-feature package syscalls 23 through 30: begin (rdi=app ID pointer, rsi=total length), write chunk (rdi=token, rsi=offset, rdx=bytes pointer, r8=length), commit (rdi=token), abort (rdi=token), uninstall (rdi=app ID pointer), enumerate (rdi=output pointer, rsi=capacity), read-only ISO source length (rdi=index), and source read (rdi=index, rsi=offset, rdx=destination, r8=length); identity comes from kernel task state, never user-supplied bytes.

- [x] Step 1: Add failing host mapping tests for non-installer denial, bad user pointers, chunk bounds, ISO package-source bounds, and install errors reaching ring 3.
- [x] Step 2: Run the focused mapping suite and preserve RED.
- [x] Step 3: Implement the read-only ISO package source and ring 3 installer task; stream two signed packages into a fresh dedicated package VMDK.
- [x] Step 4: Build clean UEFI images and run host, existing M0/M1 protection, and package-service mapping regressions.
- [x] Step 5: Verify the VMware template rejects physicalDrive and pre-existing disk declarations before launching any new guest.

### Task 6: Ring 3 Package Capability Invocation

**Files:**
- Create: M23-PACKAGE-SDK/src/package_loader.rs, user/package-app-abi.inc, and two independent package provider apps.
- Modify: M23-PACKAGE-SDK/src/arch/ring.rs and existing test task setup in the new stage.
- Test: M23-PACKAGE-SDK/tests/package_loader.rs and invocation tests.

**Interfaces:**
- Consumes: committed PackageView, CapabilityRegistry::resolve, existing Image::parse and ring 3 page mapping.
- Produces: PackageLoader::invoke(caller, capability_id, request: CapabilityRequest, input, output) -> Result<usize, InvokeError>; request carries bounded input/output schema IDs and versions; package identity comes only from the installed registry entry. Test-feature syscall 31 invokes it with rdi=capability ID pointer, rsi=request pointer, rdx=input pointer, r8=input length, r9=output pointer, and r10=output capacity; caller identity comes from kernel task state. Syscall 31 follows the ISO source length/read calls added as 29 and 30 in Task 5.

- [x] Step 1: Add failing tests for valid provider entry, wrong input schema, wrong output schema, missing permission, invalid ELF, bad entrypoint, output overflow, caller denial, and revoked handle.
- [x] Step 2: Run focused loader/invocation tests and retain RED.
- [x] Step 3: Implement one-at-a-time ring 3 dispatch into a verified installed ELF using the existing ELF parser; keep task identity bound to app ID and package generation.
- [x] Step 4: Run guest-observable echo and structured-output calls for both independent packages; verify the wrong package/caller and post-uninstall call fail closed.
- [x] Step 5: Run focused host tests and full regression in M23-PACKAGE-SDK.

### Task 7: Integrated QEMU and VMware Acceptance

**Files:**
- Create: M23-PACKAGE-SDK/scripts/test-package-qemu.py, scripts/test-package-vmware.ps1, dist/M23-PACKAGE-SDK-ACCEPTANCE.md, and dist/M23-PACKAGE-SDK-FAILURES.md.
- Modify: D:/ai/aios/AIOS-CHECKPOINT.md atomically after each subtask.

**Interfaces:**
- Consumes: package builder, two signed package fixtures, guest installer, invocation ABI, dedicated file-backed VMDK.
- Produces: per-hypervisor result, ISO/package/key-ID/serial/harness/disk hashes, fault history, coverage limits, and next step.

- [x] Step 1: Add failing harness assertions for fresh guest inventory, dedicated disk, installed package count, both capability calls, rejection cases, uninstall revocation, cold restart, and allowed LBA range.
- [x] Step 2: Build packages and ISO; verify hashes before guest startup.
- [x] Step 3: Run QEMU on a fresh guest if the local UEFI firmware is available; otherwise record NOT RUN and why.
- [x] Step 4: Run Windows VMware on fresh guests created by the harness; require baseline VM inventory restoration and no remaining test guest.
- [x] Step 5: Inject package-store write and flush failures on dedicated file-backed test disks; preserve original failures and rerun all related tests.
- [x] Step 6: Recompute every source, package, ISO, serial, harness, VMDK, and acceptance-report hash; atomically mark only observed results in AIOS-CHECKPOINT.md.
- [x] Step 7: Reconcile M2.3 acceptance against AIOS-MILESTONES.md; leave M3.1, M4.x, and RELEASE-INTEGRATED pending.

---

## Plan self-review

- Spec coverage: manifest/version/schema, real signature, chunked atomic store, guest source/install, permission policy, ring 3 invocation, uninstall revocation, QEMU/VMware evidence, and explicit scope limits each have a task.
- Step scan: every task begins with a failing test or harness assertion, runs it, implements one bounded layer, and retests before proceeding. The store cases explicitly cover copy-forward when adding a second package, and the guest ABI reserves syscalls 23-31 for package operations in the isolated M2.3 stage.
- Type consistency: PackageView feeds TrustStore and PackageStore; committed generations feed CapabilityRegistry; capability handles feed PackageLoader::invoke.
- Review focus: all five failure classes above map to parser, verifier, store, registry, and invocation test tasks.
- Proportion: implementation details are limited to fixed interfaces, constraints, tests, and acceptance commands; algorithm bodies remain for the implementer.

## Handoff

The design and implementation plan were approved by the user. Execution method: native task-by-task work by the current agent, with regression evidence per task and a final independent review; this plan is tightly coupled across storage, registry, and ring 3 interfaces.
