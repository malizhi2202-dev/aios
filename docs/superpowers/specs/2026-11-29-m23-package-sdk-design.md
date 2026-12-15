# M2.3 Package and SDK Design

Status: User-approved for implementation. Tasks 1–4 are complete; guest installer and integrated acceptance remain pending.

## Intent

Implement the M2.3 package, SDK, and capability registry gate: two independently built applications install into AIOS, their capability declarations are discovered automatically, a validated ring 3 package can answer a capability call, incompatible version/signature/schema inputs are rejected, and uninstall makes the removed application's capabilities unavailable.

The user approved a single signed package file per application for this implementation.

## Goals

- Define a bounded, versioned package manifest with app identity/version, required AIOS package ABI, executable length/hash, capability IDs, input/output schema IDs and versions, requested permissions, and side-effect declarations.
- Build and verify real public-key signatures; never substitute a checksum or test stub for signature verification.
- Stream packages larger than the existing 2 KiB ring 3 write limit without exposing a partially installed package.
- Use a system-owned package area distinct from per-task workspace storage.
- Install two packages from a read-only ISO source inside the guest, discover both, execute a ring 3 capability call from a validated installed package, refuse invalid or incompatible packages, and reject calls after uninstall.
- Keep package storage and testing on newly created file-backed virtual disks and isolated guests. Do not attach physical disks or modify existing VMs. Do not add a timer.

## Non-goals

- A network marketplace, automatic update service, GUI installer, or optional MCP bridge.
- Production signing-key provisioning or key rotation. M2.3 acceptance uses a test key whose private component never enters the guest image.
- General POSIX filesystem behavior.
- Full workflow orchestration and simultaneous multi-task application scheduling; these remain part of M3.1. M2.3 provides a bounded single-call path to a validated installed package.
- Loading an unsigned, invalid, or policy-denied ELF. Every package executable must pass signature and existing ELF validation and run under an identity bound to its installed package.

## Existing architecture and constraints

- M2.1's read-only boot bundle contains a fixed number of ELF files and CRCs. CRC protects against accidental corruption and does not authenticate a package.
- M2.1 has a bounded ELF64 parser and ring 3 task construction, but no dynamic package registry or package-backed invocation path.
- M2.2 C4 FileStore is scoped to task workspaces. Its current guest fixture allocates 34 sectors per workspace; dual banks and metadata leave 16 sectors, or 8 KiB. Existing ELF samples are 9,984 B and 183,448 B.
- C4's ring 3 write syscall accepts at most 2 KiB and replaces a whole file. Reusing it for application packages would neither fit the current workspace allocation nor provide chunked atomic installation.
- The offline Cargo cache contains p256 0.13.2 and its no_std dependencies. No package-signature verifier has yet been compiled for the UEFI target.

The M2.2 C4 crate and acceptance artifacts remain unchanged. M2.3 will be a separately versioned project/stage and will add a system package store rather than enlarging task workspaces. For acceptance, the host builds an ISO containing two independently signed packages; the guest installer reads them from that read-only source and writes only to its newly created file-backed package disk. Host-side prepopulation of the installed package region does not count as an install pass.

## Approaches

1. **Single signed .aiospkg file per app — proposed.** One canonical manifest, ELF payload, content hash, and signature form one bounded object. A package-store generation publishes the object only after full verification. Discovery scans committed package entries. This keeps the signature and install record aligned and gives uninstall one package entry to remove. It needs a bounded streaming installer and package verifier.
2. **Separate manifest, ELF, and signature files.** Easier to inspect and replace individual parts. It needs a multi-file transaction or a separate commit marker; otherwise a restart can discover a partially installed app. It uses more catalogue entries and cleanup logic.
3. **Static catalogue built into the ISO.** Simple to verify at boot, but rejected because it does not prove post-boot installation or uninstall revocation.

Approach 1 is selected: each app has one atomic package object, and discovery scans committed entries.

## Selected package and trust format

- Use a bounded canonical binary manifest in package format version 1. Do not use a permissive parser or accept alternate encodings for signed fields.
- Include a unique app ID, app version, required package ABI range, manifest schema version, ELF byte length and SHA-256, and a bounded list of capabilities.
- Each capability declares a stable ASCII ID, input and output schema IDs with explicit versions, requested permission IDs, and side-effect flags. The installer validates both schema declarations and the platform-supported schema registry. A package request never grants itself a permission.
- Use ECDSA P-256 with SHA-256 and a fixed-width canonical signature. The signing input covers the canonical manifest and ELF hash. Reject unknown key IDs, invalid signatures, non-canonical signatures, hash mismatches, and unsupported formats.
- Pin a test public key in the isolated test image. Keep the test private key in the host-side test fixture only. The P-256 crate is a candidate based on the offline cache; UEFI no_std compilation and verification vectors must pass before this choice is accepted.

## Package store and install lifecycle

- The test guest receives a fresh 4 MiB file-backed VMDK with 8,192 sectors. Reserve a dedicated system-owned 2,048-sector region beginning at LBA 256. This range ends at LBA 2,304 and is separate from C4 workspace ranges.
- Use two banks. Each 1,024-sector bank reserves one manifest sector and has 1,023 data sectors. Cap each package at 240 KiB and the M2.3 acceptance set at two installed packages. Two maximum-size package files consume 960 data sectors plus metadata, within one bank's capacity.
- Add a separate PackageStore with an explicit trusted installer identity. Do not modify C4 FileStore. The ring 3 installer streams sequential chunks of at most 2 KiB into the inactive bank. The active catalogue stays authoritative during staging.
- Read package bytes from the read-only ISO source through a bounded source reader. Only the trusted guest installer may stream them into PackageStore; the test harness must not seed installed entries on disk.
- Before publishing, validate package framing and bounds, app/version uniqueness, supported schema versions, package signature, payload hash, ELF structure, declared permissions and capacity. Any error leaves the active package catalogue unchanged.
- Flush payload data before writing the new catalogue generation; flush again before reporting success. A failed write/flush fences the package store and reports an error, never success.
- On restart, enumerate only committed package entries, revalidate each package, and rebuild the in-memory capability registry from valid entries. Uncommitted staging data is ignored.
- Uninstall removes the package through a generation change, invalidates all live capability handles for that app, then makes the app absent from discovery. A failed or uncertain commit leaves the service fenced and does not claim uninstall succeeded.

## SDK and authorization behavior

- A host-side package builder turns a source manifest and ELF into a signed .aiospkg. It validates the same limits as the guest installer.
- The registry exposes capability metadata and schema versions. A bounded ring 3 invocation ABI dispatches one capability call into the validated installed ELF. The dispatcher checks caller task identity, installed package generation, input schema/version, permission policy, and side-effect policy before entering the provider.
- Package declarations request permissions; they never grant them. A trusted system-owned policy decides which requested permissions are granted. M2.3 guest acceptance uses an explicit test-only allowlist; interactive user approval and its recovery behavior are part of M3.2.
- The M2.3 guest test calls each installed package capability, uninstalls one package, then verifies the removed provider cannot be entered while the other package still responds. Multi-task scheduling and concurrent app calls remain M3.1.
- The kernel retains final authority over the installer identity and caller task identity; package bytes do not supply trusted identity.

## Verification plan

1. Host tests first: valid package; malformed/truncated/oversize lengths; arithmetic overflow; unsupported format/runtime/schema; duplicate app or capability IDs; invalid ELF; altered payload; wrong key; bad/non-canonical signature; missing permission; chunk ordering/retry; full store; and atomic rollback.
2. Fault tests inject write and flush errors at each package staging/commit boundary. Verify the previous generation remains discoverable until a successful commit and no false success is reported.
3. Build two independently signed packages and place them on a read-only ISO. In a fresh guest, have the ring 3 installer stream both to the dedicated package disk, confirm automatic discovery and declared schemas, and call each package through the ring 3 invocation ABI.
4. Reject wrong-version, wrong-signature, wrong-schema, wrong-permission, and malformed package cases in host tests and guest-observable outcomes.
5. Uninstall one package; confirm its provider cannot be entered while the other package remains callable. Cold restart and repeat the check without reinstalling the removed package.
6. Run QEMU and Windows VMware separately when the required UEFI firmware is available. Record NOT RUN when it is not. Record ISO, package, key ID, serial, harness, and dedicated VMDK hashes; verify the allowed disk region and VM inventory.

## Selected implementation decisions and boundaries

- Approved: signed single-file package; implementation is underway in the isolated M23-PACKAGE-SDK stage.
- Selected and host/UEFI checked: P-256 ECDSA/SHA-256 with canonical fixed-width signatures. Production key provisioning and rotation remain out of scope.
- Implemented bounds: 240 KiB per package, two installed packages, and a 2,048-sector system package region on the planned 4 MiB test disk.
- Task 4 policy uses a bounded schema allowlist, exact app/capability grant rules, and explicit permission and side-effect subsets. Each package binds to one runtime task in M2.3; concurrent tasks remain M3.1 work.
- Builder-check questions resolved as project calls: packages enter the guest from a read-only ISO; M2.3 includes a real single-app ring 3 call path while M3.1 adds concurrency; a trusted system policy grants requested permissions, with the M2.3 guest using a test-only allowlist and M3.2 adding user-facing approval.
- Signature verification, chunked package storage, cold-restart discovery, policy enforcement, and handle revocation have host implementations and tests. Guest ISO installation, ring 3 invocation, and QEMU/VMware acceptance remain pending.
- Existing M2.2 acceptance remains separate. M2.3 completion will not mark M3.1, M4.x, or RELEASE-INTEGRATED as passed.
