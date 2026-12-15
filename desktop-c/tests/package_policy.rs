#[path = "support/package_sdk.rs"]
mod package_sdk;

use aios::package_policy::{CapabilityGrant, PackagePolicy, PolicyError, SupportedSchema};
use aios::package_store::{PackageStore, StoreError};
use package_sdk::{install, install_view, package, scratch, MemoryDisk, INSTALLER};

fn schemas() -> [SupportedSchema<'static>; 1] {
    [SupportedSchema { id: "text.v1", version: 1 }]
}

fn grant<'a>(permissions: &'a [&'a str], side_effect_flags: u16) -> [CapabilityGrant<'a>; 1] {
    [CapabilityGrant {
        app_id: "org.example.policy",
        capability_id: "policy.v1",
        permissions,
        side_effect_flags,
    }]
}

#[test]
fn allows_only_explicitly_granted_permissions_with_supported_schemas() {
    let permissions = ["device.log"];
    let grants = grant(&permissions, 1);
    let schemas = schemas();
    let policy = PackagePolicy::new(1, &schemas, &grants);
    let bytes = package(
        "org.example.policy", [1, 0, 0], "policy.v1", &permissions, 1,
        1, 1, "text.v1", 1, "text.v1", 1,
    );
    assert_eq!(policy.check_package(&install_view(&bytes)), Ok(()));
}

#[test]
fn rejects_permissions_and_side_effects_that_the_trusted_policy_does_not_grant() {
    let no_permissions: [&str; 0] = [];
    let grants = grant(&no_permissions, 0);
    let schemas = schemas();
    let policy = PackagePolicy::new(1, &schemas, &grants);
    let with_permission = package(
        "org.example.policy", [1, 0, 0], "policy.v1", &["device.log"], 0,
        1, 1, "text.v1", 1, "text.v1", 1,
    );
    assert_eq!(
        policy.check_package(&install_view(&with_permission)),
        Err(PolicyError::PermissionDenied),
    );

    let with_side_effect = package(
        "org.example.policy", [1, 0, 0], "policy.v1", &[], 1,
        1, 1, "text.v1", 1, "text.v1", 1,
    );
    assert_eq!(
        policy.check_package(&install_view(&with_side_effect)),
        Err(PolicyError::SideEffectDenied),
    );

    let unsupported_side_effect = package(
        "org.example.policy", [1, 0, 0], "policy.v1", &[], 0x8000,
        1, 1, "text.v1", 1, "text.v1", 1,
    );
    assert_eq!(
        policy.check_package(&install_view(&unsupported_side_effect)),
        Err(PolicyError::SideEffectDenied),
    );
}

#[test]
fn rejects_incompatible_abi_and_unregistered_schema_versions() {
    let permissions: [&str; 0] = [];
    let grants = grant(&permissions, 0);
    let schemas = schemas();
    let policy = PackagePolicy::new(1, &schemas, &grants);
    let wrong_abi = package(
        "org.example.policy", [1, 0, 0], "policy.v1", &[], 0,
        2, 2, "text.v1", 1, "text.v1", 1,
    );
    assert_eq!(
        policy.check_package(&install_view(&wrong_abi)),
        Err(PolicyError::UnsupportedAbi),
    );

    let wrong_schema = package(
        "org.example.policy", [1, 0, 0], "policy.v1", &[], 0,
        1, 1, "text.v1", 2, "text.v1", 1,
    );
    assert_eq!(
        policy.check_package(&install_view(&wrong_schema)),
        Err(PolicyError::UnsupportedSchema),
    );
}

#[test]
fn denied_policy_does_not_publish_an_installed_package() {
    let no_permissions: [&str; 0] = [];
    let grants = grant(&no_permissions, 0);
    let schemas = schemas();
    let policy = PackagePolicy::new(1, &schemas, &grants);
    let bytes = package(
        "org.example.policy", [1, 0, 0], "policy.v1", &["network.tcp"], 0,
        1, 1, "text.v1", 1, "text.v1", 1,
    );
    let mut disk = MemoryDisk::new();
    let mut scratch = scratch();
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    assert_eq!(
        install(&mut store, "org.example.policy", &bytes, &policy),
        Err(StoreError::PolicyDenied),
    );
    assert!(store.list_installed(INSTALLER).unwrap().is_empty());
}

#[test]
fn package_declarations_cannot_self_grant_a_capability() {
    let no_permissions: [&str; 0] = [];
    let grants = grant(&no_permissions, 0);
    let schemas = schemas();
    let policy = PackagePolicy::new(1, &schemas, &grants);
    let bytes = package(
        "org.example.selfgrant", [1, 0, 0], "policy.v1", &[], 0,
        1, 1, "text.v1", 1, "text.v1", 1,
    );
    assert_eq!(
        policy.check_package(&install_view(&bytes)),
        Err(PolicyError::CapabilityDenied),
    );
}
