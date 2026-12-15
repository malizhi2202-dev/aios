#[path = "support/package_sdk.rs"]
mod package_sdk;

use aios::package_policy::{CapabilityGrant, PackagePolicy, SupportedSchema};
use aios::package_store::{AppId, PackageStore};
use aios::capability_registry::{CapabilityRegistry, RegistryError};
use aios::package_signature::{SignatureError, TrustStore};
use aios::task_workspace::{TaskDirectory, TaskLimits, WorkspaceId, MAX_TASKS};
use package_sdk::{install, package, scratch, MemoryDisk, INSTALLER, TASK_A, TASK_B};
use sha2::{Digest, Sha256};

fn discover<'a>(
    store: &mut PackageStore<'a, MemoryDisk>,
    policy: &PackagePolicy<'_>,
) -> Result<CapabilityRegistry, RegistryError> {
    CapabilityRegistry::discover(store, &TrustStore::test_store(), policy)
}

static SCHEMAS: [SupportedSchema<'static>; 1] = [SupportedSchema { id: "text.v1", version: 1 }];

fn policy<'a>(grants: &'a [CapabilityGrant<'a>]) -> PackagePolicy<'a> {
    PackagePolicy::new(1, &SCHEMAS, grants)
}

fn grant<'a>(app_id: &'a str, capability_id: &'a str) -> CapabilityGrant<'a> {
    CapabilityGrant {
        app_id,
        capability_id,
        permissions: &["device.log"],
        side_effect_flags: 1,
    }
}

#[test]
fn discovers_two_apps_and_resolves_schema_and_generation_bound_handles() {
    let grants = [
        grant("org.example.alpha", "alpha.echo.v1"),
        grant("org.example.beta", "beta.echo.v1"),
    ];
    let policy = policy(&grants);
    let first = package("org.example.alpha", [1, 0, 0], "alpha.echo.v1", &["device.log"], 1, 1, 1, "text.v1", 1, "text.v1", 1);
    let second = package("org.example.beta", [1, 0, 0], "beta.echo.v1", &["device.log"], 1, 1, 1, "text.v1", 1, "text.v1", 1);
    let mut disk = MemoryDisk::new();
    let mut scratch = scratch();
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    install(&mut store, "org.example.alpha", &first, &policy).unwrap();
    install(&mut store, "org.example.beta", &second, &policy).unwrap();
    drop(store);
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();

    let mut registry = discover(&mut store, &policy).unwrap();
    registry.bind_app_task(AppId::parse("org.example.alpha").unwrap(), TASK_A).unwrap();
    registry.bind_app_task(AppId::parse("org.example.beta").unwrap(), TASK_B).unwrap();
    let alpha = registry.resolve(TASK_A, "alpha.echo.v1", "text.v1", 1).unwrap();
    let beta = registry.resolve(TASK_B, "beta.echo.v1", "text.v1", 1).unwrap();
    assert_eq!(alpha.app_id(), "org.example.alpha");
    assert_eq!(alpha.output_schema(), "text.v1");
    assert_eq!(alpha.permissions().collect::<Vec<_>>(), ["device.log"]);
    assert_eq!(registry.validate_handle(alpha, TASK_A), Ok(()));
    assert_eq!(registry.validate_handle(beta, TASK_B), Ok(()));
    assert_eq!(
        registry.resolve(TASK_A, "alpha.echo.v1", "binary.v1", 1),
        Err(RegistryError::SchemaMismatch),
    );
    assert_eq!(
        registry.resolve(TASK_B, "alpha.echo.v1", "text.v1", 1),
        Err(RegistryError::CallerDenied),
    );
    assert_eq!(
        registry.resolve(TASK_A, "alpha.echo.v1", "text.v1", 2),
        Err(RegistryError::SchemaMismatch),
    );
}

#[test]
fn revoking_one_app_stales_its_handles_and_preserves_the_peer() {
    let grants = [
        grant("org.example.alpha", "alpha.echo.v1"),
        grant("org.example.beta", "beta.echo.v1"),
    ];
    let policy = policy(&grants);
    let first = package("org.example.alpha", [1, 0, 0], "alpha.echo.v1", &["device.log"], 1, 1, 1, "text.v1", 1, "text.v1", 1);
    let second = package("org.example.beta", [1, 0, 0], "beta.echo.v1", &["device.log"], 1, 1, 1, "text.v1", 1, "text.v1", 1);
    let mut disk = MemoryDisk::new();
    let mut scratch = scratch();
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    install(&mut store, "org.example.alpha", &first, &policy).unwrap();
    install(&mut store, "org.example.beta", &second, &policy).unwrap();
    drop(store);
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    let mut registry = discover(&mut store, &policy).unwrap();
    let alpha_id = AppId::parse("org.example.alpha").unwrap();
    let beta_id = AppId::parse("org.example.beta").unwrap();
    registry.bind_app_task(alpha_id, TASK_A).unwrap();
    registry.bind_app_task(beta_id, TASK_B).unwrap();
    let alpha = registry.resolve(TASK_A, "alpha.echo.v1", "text.v1", 1).unwrap();
    let beta = registry.resolve(TASK_B, "beta.echo.v1", "text.v1", 1).unwrap();

    assert_eq!(registry.revoke_app(beta_id, beta.generation() + 1), Err(RegistryError::StaleGeneration));
    registry.revoke_app(beta_id, beta.generation()).unwrap();
    assert_eq!(registry.validate_handle(beta, TASK_B), Err(RegistryError::StaleGeneration));
    assert_eq!(registry.validate_handle(alpha, TASK_A), Ok(()));
    assert_eq!(registry.resolve(TASK_B, "beta.echo.v1", "text.v1", 1), Err(RegistryError::NotFound));
}

#[test]
fn rejects_duplicate_capability_ids_across_packages() {
    let grants = [
        grant("org.example.alpha", "shared.echo.v1"),
        grant("org.example.beta", "shared.echo.v1"),
    ];
    let policy = policy(&grants);
    let first = package("org.example.alpha", [1, 0, 0], "shared.echo.v1", &["device.log"], 1, 1, 1, "text.v1", 1, "text.v1", 1);
    let second = package("org.example.beta", [1, 0, 0], "shared.echo.v1", &["device.log"], 1, 1, 1, "text.v1", 1, "text.v1", 1);
    let mut disk = MemoryDisk::new();
    let mut scratch = scratch();
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    install(&mut store, "org.example.alpha", &first, &policy).unwrap();
    install(&mut store, "org.example.beta", &second, &policy).unwrap();
    assert!(matches!(discover(&mut store, &policy), Err(RegistryError::DuplicateCapability)));
}

#[test]
fn replacing_a_duplicate_app_id_keeps_only_one_registry_entry() {
    let grants = [grant("org.example.alpha", "alpha.echo.v1")];
    let policy = policy(&grants);
    let first = package("org.example.alpha", [1, 0, 0], "alpha.echo.v1", &["device.log"], 1, 1, 1, "text.v1", 1, "text.v1", 1);
    let replacement = package("org.example.alpha", [2, 0, 0], "alpha.echo.v1", &["device.log"], 1, 1, 1, "text.v1", 1, "text.v1", 1);
    let mut disk = MemoryDisk::new();
    let mut scratch = scratch();
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    install(&mut store, "org.example.alpha", &first, &policy).unwrap();
    install(&mut store, "org.example.alpha", &replacement, &policy).unwrap();
    let registry = discover(&mut store, &policy).unwrap();
    assert_eq!(registry.len(), 1);
}

#[test]
fn rejects_duplicate_app_ids_in_a_committed_catalogue() {
    let grants = [
        grant("org.example.alpha", "alpha.echo.v1"),
        grant("org.example.beta", "beta.echo.v1"),
    ];
    let policy = policy(&grants);
    let first = package("org.example.alpha", [1, 0, 0], "alpha.echo.v1", &["device.log"], 1, 1, 1, "text.v1", 1, "text.v1", 1);
    let second = package("org.example.beta", [1, 0, 0], "beta.echo.v1", &["device.log"], 1, 1, 1, "text.v1", 1, "text.v1", 1);
    let mut disk = MemoryDisk::new();
    let mut scratch = scratch();
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    install(&mut store, "org.example.alpha", &first, &policy).unwrap();
    install(&mut store, "org.example.beta", &second, &policy).unwrap();
    drop(store);

    // The generation-2 catalogue is in bank 1 at LBA 1280. Copy the first
    // app ID into the second entry and recompute the catalogue CRC.
    let manifest = &mut disk.sectors[1280];
    manifest[112] = manifest[32];
    let first_id = manifest[33..65].to_vec();
    manifest[113..145].copy_from_slice(&first_id);
    let crc = test_crc32(&manifest[..508]);
    manifest[508..512].copy_from_slice(&crc.to_le_bytes());

    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    match discover(&mut store, &policy) {
        Err(error) => assert_eq!(error, RegistryError::Store(aios::package_store::StoreError::Corrupt)),
        Ok(registry) => panic!("duplicate app IDs were accepted: {} entries", registry.len()),
    }
}

#[test]
fn cold_discovery_rechecks_the_package_signature_after_storage_hash_matches() {
    let grants = [grant("org.example.alpha", "alpha.echo.v1")];
    let policy = policy(&grants);
    let bytes = package("org.example.alpha", [1, 0, 0], "alpha.echo.v1", &["device.log"], 1, 1, 1, "text.v1", 1, "text.v1", 1);
    let mut disk = MemoryDisk::new();
    let mut scratch = scratch();
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    install(&mut store, "org.example.alpha", &bytes, &policy).unwrap();
    drop(store);

    // Flip one signature byte, then update the catalogue's ordinary SHA-256
    // and CRC so only public-key verification can detect the tampering.
    let (length, start_sector) = {
        let manifest = &disk.sectors[256];
        (
            u32::from_le_bytes(manifest[71..75].try_into().unwrap()) as usize,
            u16::from_le_bytes(manifest[75..77].try_into().unwrap()) as usize,
        )
    };
    let data_start = 257 + start_sector;
    let mut stored = vec![0; length];
    for sector_offset in 0..length.div_ceil(512) {
        let begin = sector_offset * 512;
        let count = (length - begin).min(512);
        stored[begin..begin + count].copy_from_slice(
            &disk.sectors[data_start + sector_offset][..count],
        );
    }
    let signature_byte = length - 1;
    stored[signature_byte] ^= 1;
    disk.sectors[data_start + signature_byte / 512][signature_byte % 512] ^= 1;
    let digest = Sha256::digest(&stored);
    let manifest = &mut disk.sectors[256];
    manifest[79..111].copy_from_slice(&digest);
    let crc = test_crc32(&manifest[..508]);
    manifest[508..512].copy_from_slice(&crc.to_le_bytes());

    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    match discover(&mut store, &policy) {
        Err(error) => assert_eq!(error, RegistryError::Signature(SignatureError::InvalidSignature)),
        Ok(registry) => panic!("invalid signature registered {} capabilities", registry.len()),
    }
}

#[test]
fn shared_provider_is_authorized_by_kernel_resolved_workspace() {
    let grants = [grant("org.example.alpha", "alpha.echo.v1")];
    let policy = policy(&grants);
    let bytes = package("org.example.alpha", [1, 0, 0], "alpha.echo.v1", &["device.log"], 1, 1, 1, "text.v1", 1, "text.v1", 1);
    let mut disk = MemoryDisk::new();
    let mut scratch = scratch();
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    install(&mut store, "org.example.alpha", &bytes, &policy).unwrap();
    drop(store);
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    let mut registry = discover(&mut store, &policy).unwrap();
    let app_id = AppId::parse("org.example.alpha").unwrap();

    let workspace_a = WorkspaceId::from_kernel(11).unwrap();
    let workspace_b = WorkspaceId::from_kernel(22).unwrap();
    let workspace_outside = WorkspaceId::from_kernel(33).unwrap();
    let mut tasks = TaskDirectory::new();
    let task_a = tasks.spawn(workspace_a, TaskLimits::new(4, 128, 2, 3)).unwrap();
    let task_b = tasks.spawn(workspace_b, TaskLimits::new(4, 128, 2, 3)).unwrap();
    let outsider = tasks.spawn(workspace_outside, TaskLimits::new(4, 128, 2, 3)).unwrap();

    registry.bind_app_workspace(app_id, workspace_a).unwrap();
    registry.bind_app_workspace(app_id, workspace_b).unwrap();
    registry.bind_app_workspace(app_id, workspace_b).unwrap();

    let handle_a = registry.resolve_for_task(&tasks, task_a, "alpha.echo.v1", "text.v1", 1).unwrap();
    let handle_b = registry.resolve_for_task(&tasks, task_b, "alpha.echo.v1", "text.v1", 1).unwrap();
    assert_eq!(handle_a, handle_b);
    assert_eq!(registry.validate_handle_for_task(&tasks, handle_a, task_a), Ok(()));
    assert_eq!(registry.validate_handle_for_task(&tasks, handle_b, task_b), Ok(()));
    assert_eq!(
        registry.resolve_for_task(&tasks, outsider, "alpha.echo.v1", "text.v1", 1),
        Err(RegistryError::WorkspaceDenied),
    );

    tasks.exit(task_b).unwrap();
    assert_eq!(
        registry.resolve_for_task(&tasks, task_b, "alpha.echo.v1", "text.v1", 1),
        Err(RegistryError::CallerDenied),
    );
    assert_eq!(registry.validate_handle_for_task(&tasks, handle_a, task_a), Ok(()));
}

#[test]
fn child_workspace_grants_can_be_revoked_without_revoking_the_owner() {
    let grants = [grant("org.example.alpha", "alpha.echo.v1")];
    let policy = policy(&grants);
    let bytes = package("org.example.alpha", [1, 0, 0], "alpha.echo.v1", &["device.log"], 1, 1, 1, "text.v1", 1, "text.v1", 1);
    let mut disk = MemoryDisk::new();
    let mut scratch = scratch();
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    install(&mut store, "org.example.alpha", &bytes, &policy).unwrap();
    drop(store);
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    let mut registry = discover(&mut store, &policy).unwrap();
    let app = AppId::parse("org.example.alpha").unwrap();
    let owner = WorkspaceId::from_kernel(11).unwrap();
    let child = WorkspaceId::from_kernel(12).unwrap();
    let mut tasks = TaskDirectory::new();
    let owner_task = tasks.spawn(owner, TaskLimits::new(4, 128, 2, 3)).unwrap();
    let child_task = tasks.spawn(child, TaskLimits::new(4, 128, 2, 3)).unwrap();
    registry.bind_app_workspace(app, owner).unwrap();
    registry.bind_app_workspace(app, child).unwrap();

    assert!(registry.resolve_for_task(&tasks, child_task, "alpha.echo.v1", "text.v1", 1).is_ok());
    assert_eq!(registry.revoke_app_workspace(app, child), Ok(()));
    assert_eq!(registry.revoke_app_workspace(app, child), Ok(()));
    assert_eq!(
        registry.resolve_for_task(&tasks, child_task, "alpha.echo.v1", "text.v1", 1),
        Err(RegistryError::WorkspaceDenied),
    );
    assert!(registry.resolve_for_task(&tasks, owner_task, "alpha.echo.v1", "text.v1", 1).is_ok());
}

#[test]
fn workspace_grants_are_bounded_and_revoked_with_the_app() {
    let grants = [
        grant("org.example.alpha", "alpha.echo.v1"),
        grant("org.example.beta", "beta.echo.v1"),
    ];
    let policy = policy(&grants);
    let alpha = package("org.example.alpha", [1, 0, 0], "alpha.echo.v1", &["device.log"], 1, 1, 1, "text.v1", 1, "text.v1", 1);
    let beta = package("org.example.beta", [1, 0, 0], "beta.echo.v1", &["device.log"], 1, 1, 1, "text.v1", 1, "text.v1", 1);
    let mut disk = MemoryDisk::new();
    let mut scratch = scratch();
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    install(&mut store, "org.example.alpha", &alpha, &policy).unwrap();
    install(&mut store, "org.example.beta", &beta, &policy).unwrap();
    drop(store);
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    let mut registry = discover(&mut store, &policy).unwrap();
    let alpha_id = AppId::parse("org.example.alpha").unwrap();
    let beta_id = AppId::parse("org.example.beta").unwrap();
    let mut tasks = TaskDirectory::new();

    for workspace in 1..=MAX_TASKS as u64 {
        let workspace_id = WorkspaceId::from_kernel(workspace).unwrap();
        let task = tasks.spawn(workspace_id, TaskLimits::new(1, 32, 1, 1)).unwrap();
        registry.bind_app_workspace(alpha_id, workspace_id).unwrap();
        registry.bind_app_workspace(beta_id, workspace_id).unwrap();
        assert!(registry.resolve_for_task(&tasks, task, "alpha.echo.v1", "text.v1", 1).is_ok());
    }
    let overflow_workspace = WorkspaceId::from_kernel(99).unwrap();
    assert_eq!(
        registry.bind_app_workspace(alpha_id, overflow_workspace),
        Err(RegistryError::Capacity),
    );
    assert_eq!(
        registry.bind_app_workspace(AppId::parse("org.example.missing").unwrap(), overflow_workspace),
        Err(RegistryError::NotFound),
    );

    let generation = registry.generation();
    registry.revoke_app(alpha_id, generation).unwrap();
    assert_eq!(tasks.workspace_for(1), Ok(WorkspaceId::from_kernel(1).unwrap()));
    assert_eq!(
        registry.resolve_for_task(&tasks, 1, "alpha.echo.v1", "text.v1", 1),
        Err(RegistryError::NotFound),
    );
    assert!(registry.resolve_for_task(&tasks, 1, "beta.echo.v1", "text.v1", 1).is_ok());
}

fn test_crc32(bytes: &[u8]) -> u32 {
    let mut value = u32::MAX;
    for byte in bytes {
        value ^= u32::from(*byte);
        for _ in 0..8 {
            value = (value >> 1) ^ (0xedb8_8320 & 0u32.wrapping_sub(value & 1));
        }
    }
    !value
}
