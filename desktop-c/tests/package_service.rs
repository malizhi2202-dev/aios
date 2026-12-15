#[path = "support/package_sdk.rs"]
mod package_sdk;

use aios::package_catalog::PackageCatalog;
use aios::package_policy::{CapabilityGrant, PackagePolicy, SupportedSchema};
use aios::package_service::{
    PackageService, UserMemory, SYSCALL_PACKAGE_ABORT, SYSCALL_PACKAGE_BEGIN,
    SYSCALL_PACKAGE_COMMIT, SYSCALL_PACKAGE_ENUMERATE, SYSCALL_PACKAGE_SOURCE_LEN,
    SYSCALL_PACKAGE_SOURCE_READ, SYSCALL_PACKAGE_UNINSTALL, SYSCALL_PACKAGE_WRITE,
};
use aios::package_format::MAX_PACKAGE_BYTES;
use aios::package_signature::TrustStore;
use aios::package_store::{PackageStore, MAX_INSTALL_CHUNK};
use package_sdk::{scratch, MemoryDisk, INSTALLER};

const BASE: u64 = 0x10000;
static SCHEMAS: [SupportedSchema<'static>; 1] = [SupportedSchema { id: "text.v1", version: 1 }];
static PERMISSIONS: [&str; 1] = ["device.log"];
static GRANTS: [CapabilityGrant<'static>; 2] = [
    CapabilityGrant { app_id: "org.example.alpha", capability_id: "alpha.echo.v1", permissions: &PERMISSIONS, side_effect_flags: 1 },
    CapabilityGrant { app_id: "org.example.beta", capability_id: "beta.echo.v1", permissions: &PERMISSIONS, side_effect_flags: 1 },
];

struct UserBuffer {
    bytes: Vec<u8>,
}

impl UserBuffer {
    fn new(size: usize) -> Self { Self { bytes: vec![0; size] } }

    fn put(&mut self, address: u64, bytes: &[u8]) {
        let start = (address - BASE) as usize;
        self.bytes[start..start + bytes.len()].copy_from_slice(bytes);
    }

    fn get(&self, address: u64, len: usize) -> &[u8] {
        let start = (address - BASE) as usize;
        &self.bytes[start..start + len]
    }
}

impl UserMemory for UserBuffer {
    fn read_user(&mut self, address: u64, destination: &mut [u8]) -> bool {
        let Some(start) = address.checked_sub(BASE).and_then(|n| usize::try_from(n).ok()) else { return false; };
        let Some(end) = start.checked_add(destination.len()) else { return false; };
        let Some(source) = self.bytes.get(start..end) else { return false; };
        destination.copy_from_slice(source);
        true
    }

    fn write_user(&mut self, address: u64, source: &[u8]) -> bool {
        let Some(start) = address.checked_sub(BASE).and_then(|n| usize::try_from(n).ok()) else { return false; };
        let Some(end) = start.checked_add(source.len()) else { return false; };
        let Some(destination) = self.bytes.get_mut(start..end) else { return false; };
        destination.copy_from_slice(source);
        true
    }
}

fn package(app_id: &str, capability: &str) -> Vec<u8> {
    package_sdk::package(app_id, [1, 0, 0], capability, &["device.log"], 1, 1, 1, "text.v1", 1, "text.v1", 1)
}

fn catalog(packages: &[Vec<u8>]) -> PackageCatalog<'static> {
    let mut bytes = b"AIOSCAT1".to_vec();
    bytes.push(packages.len() as u8);
    bytes.extend([0; 7]);
    for package in packages {
        bytes.extend((package.len() as u32).to_le_bytes());
        bytes.extend(test_crc32(package).to_le_bytes());
        bytes.extend(package);
    }
    // The caller retains the leaked fixture bytes for the service lifetime.
    PackageCatalog::parse(Box::leak(bytes.into_boxed_slice())).unwrap()
}

fn service<'s>(
    disk: &'s mut MemoryDisk,
    scratch: &'s mut [u8; MAX_PACKAGE_BYTES],
    source: PackageCatalog<'static>,
) -> PackageService<'s, 'static, 'static, MemoryDisk, PackagePolicy<'static>> {
    let store = PackageStore::new(disk, INSTALLER, scratch).unwrap();
    PackageService::new(store, INSTALLER, source, TrustStore::test_store(), PackagePolicy::new(1, &SCHEMAS, &GRANTS))
}

fn test_crc32(bytes: &[u8]) -> u32 {
    let mut value = u32::MAX;
    for byte in bytes {
        value ^= u32::from(*byte);
        for _ in 0..8 { value = (value >> 1) ^ (0xedb8_8320 & 0u32.wrapping_sub(value & 1)); }
    }
    !value
}

fn install_source_zero(service: &mut PackageService<'_, 'static, 'static, MemoryDisk, PackagePolicy<'static>>, memory: &mut UserBuffer, app_id: &str) -> i64 {
    let app_ptr = BASE + 0x20;
    memory.put(app_ptr, app_id.as_bytes());
    memory.put(app_ptr + app_id.len() as u64, &[0]);
    let length = service.dispatch(INSTALLER, SYSCALL_PACKAGE_SOURCE_LEN, [0, 0, 0, 0], memory) as usize;
    assert!(length > 0 && length <= MAX_PACKAGE_BYTES);
    let token = service.dispatch(INSTALLER, SYSCALL_PACKAGE_BEGIN, [app_ptr, length as u64, 0, 0], memory);
    assert!(token > 0);
    let buffer = BASE + 0x400;
    let mut offset = 0;
    while offset < length {
        let count = (length - offset).min(MAX_INSTALL_CHUNK);
        assert_eq!(
            service.dispatch(INSTALLER, SYSCALL_PACKAGE_SOURCE_READ, [0, offset as u64, buffer, count as u64], memory),
            count as i64,
        );
        assert_eq!(
            service.dispatch(INSTALLER, SYSCALL_PACKAGE_WRITE, [token as u64, offset as u64, buffer, count as u64], memory),
            0,
        );
        offset += count;
    }
    service.dispatch(INSTALLER, SYSCALL_PACKAGE_COMMIT, [token as u64, 0, 0, 0], memory)
}

#[test]
fn denies_noninstaller_and_bad_user_pointers_without_publishing() {
    let source = catalog(&[package("org.example.alpha", "alpha.echo.v1")]);
    let mut disk = MemoryDisk::new();
    let before = disk.sectors.clone();
    let mut scratch = scratch();
    let mut service = service(&mut disk, &mut scratch, source);
    let mut memory = UserBuffer::new(8192);
    assert_eq!(service.dispatch(INSTALLER + 1, SYSCALL_PACKAGE_SOURCE_LEN, [0, 0, 0, 0], &mut memory), -1);
    assert_eq!(service.dispatch(INSTALLER, SYSCALL_PACKAGE_BEGIN, [0xdead, 100, 0, 0], &mut memory), -14);
    assert_eq!(service.dispatch(INSTALLER, SYSCALL_PACKAGE_ENUMERATE, [0xdead, 128, 0, 0], &mut memory), -14);
    assert_eq!(service.dispatch(INSTALLER, SYSCALL_PACKAGE_SOURCE_READ, [0, 0, 0xdead, 4], &mut memory), -14);
    drop(service);
    assert_eq!(disk.sectors, before);
}

#[test]
fn source_bounds_chunk_limits_and_install_failures_reach_the_calling_task() {
    let alpha = package("org.example.alpha", "alpha.echo.v1");
    let mut disk = MemoryDisk::new();
    let mut scratch = scratch();
    let mut service = service(&mut disk, &mut scratch, catalog(&[alpha.clone()]));
    let mut memory = UserBuffer::new(8192);
    let length = alpha.len();
    assert_eq!(service.dispatch(INSTALLER, SYSCALL_PACKAGE_SOURCE_LEN, [0, 0, 0, 0], &mut memory), length as i64);
    assert_eq!(service.dispatch(INSTALLER, SYSCALL_PACKAGE_SOURCE_LEN, [2, 0, 0, 0], &mut memory), -2);
    assert_eq!(service.dispatch(INSTALLER, SYSCALL_PACKAGE_SOURCE_READ, [0, length as u64, BASE + 0x100, 1], &mut memory), -22);
    assert_eq!(service.dispatch(INSTALLER, SYSCALL_PACKAGE_SOURCE_READ, [0, 0, BASE + 0x100, (MAX_INSTALL_CHUNK + 1) as u64], &mut memory), -7);

    let app_ptr = BASE + 0x20;
    memory.put(app_ptr, b"org.example.alpha\0");
    let token = service.dispatch(INSTALLER, SYSCALL_PACKAGE_BEGIN, [app_ptr, length as u64, 0, 0], &mut memory);
    assert!(token > 0);
    assert_eq!(service.dispatch(INSTALLER, SYSCALL_PACKAGE_WRITE, [token as u64, 0, 0xdead, 1], &mut memory), -14);
    assert_eq!(service.dispatch(INSTALLER, SYSCALL_PACKAGE_ABORT, [token as u64, 0, 0, 0], &mut memory), 0);

    let result = install_source_zero(&mut service, &mut memory, "org.example.alpha");
    assert!(result > 0, "commit returned {result}");
    assert_eq!(service.last_commit_error(), None);
    let output = BASE + 0x1000;
    assert_eq!(service.dispatch(INSTALLER, SYSCALL_PACKAGE_ENUMERATE, [output, 128, 0, 0], &mut memory), 1);
    assert_eq!(memory.get(output + 16, 17), b"org.example.alpha");

    assert_eq!(service.dispatch(INSTALLER, SYSCALL_PACKAGE_UNINSTALL, [app_ptr, 0, 0, 0], &mut memory), 0);
    assert_eq!(service.dispatch(INSTALLER, SYSCALL_PACKAGE_ENUMERATE, [output, 128, 0, 0], &mut memory), 0);
}

#[test]
fn policy_failure_is_returned_as_an_error_and_abort_clears_the_transaction() {
    let blocked = package("org.example.blocked", "blocked.echo.v1");
    let mut disk = MemoryDisk::new();
    let mut scratch = scratch();
    let mut service = service(&mut disk, &mut scratch, catalog(&[blocked]));
    let mut memory = UserBuffer::new(8192);
    let app_ptr = BASE + 0x20;
    memory.put(app_ptr, b"org.example.blocked\0");
    let length = service.dispatch(INSTALLER, SYSCALL_PACKAGE_SOURCE_LEN, [0, 0, 0, 0], &mut memory) as u64;
    let token = service.dispatch(INSTALLER, SYSCALL_PACKAGE_BEGIN, [app_ptr, length, 0, 0], &mut memory) as u64;
    let buffer = BASE + 0x400;
    let mut offset = 0usize;
    while offset < length as usize {
        let count = (length as usize - offset).min(MAX_INSTALL_CHUNK);
        service.dispatch(INSTALLER, SYSCALL_PACKAGE_SOURCE_READ, [0, offset as u64, buffer, count as u64], &mut memory);
        service.dispatch(INSTALLER, SYSCALL_PACKAGE_WRITE, [token, offset as u64, buffer, count as u64], &mut memory);
        offset += count;
    }
    assert_eq!(service.dispatch(INSTALLER, SYSCALL_PACKAGE_COMMIT, [token, 0, 0, 0], &mut memory), -13);
    assert_eq!(service.dispatch(INSTALLER, SYSCALL_PACKAGE_ABORT, [token, 0, 0, 0], &mut memory), 0);
    assert_eq!(service.dispatch(INSTALLER, SYSCALL_PACKAGE_BEGIN, [app_ptr, length, 0, 0], &mut memory), 2);
}
