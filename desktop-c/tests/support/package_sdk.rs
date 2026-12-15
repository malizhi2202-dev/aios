use aios::block::{BlockRead, BlockWrite, Error as Io, SECTOR};
use aios::package_builder::{build_signed_package, CapabilityManifest, PackageManifest};
use aios::package_format::{PackageView, MAX_PACKAGE_BYTES};
use aios::package_signature::TEST_KEY_ID;
use aios::package_store::{PackageInstallPolicy, PackageStore, StoreError, TaskIdentity, MAX_INSTALL_CHUNK};

pub const INSTALLER: TaskIdentity = 7;
#[allow(dead_code)]
pub const TASK_A: TaskIdentity = 21;
#[allow(dead_code)]
pub const TASK_B: TaskIdentity = 22;
const TEST_KEY_HEX: &str = include_str!("../fixtures/test-signing-key.hex");
pub const VALID_ELF: &[u8] = include_bytes!("../../dist/user-check.elf");

pub struct MemoryDisk {
    pub sectors: Vec<[u8; SECTOR]>,
}

impl MemoryDisk {
    pub fn new() -> Self { Self { sectors: vec![[0; SECTOR]; 8192] } }
}

impl BlockRead for MemoryDisk {
    fn sectors(&self) -> u64 { self.sectors.len() as u64 }

    fn read_sector(&mut self, lba: u64, out: &mut [u8; SECTOR]) -> Result<(), Io> {
        *out = *self.sectors.get(lba as usize).ok_or(Io::Bounds)?;
        Ok(())
    }
}

impl BlockWrite for MemoryDisk {
    fn write_sector(&mut self, lba: u64, bytes: &[u8; SECTOR]) -> Result<(), Io> {
        *self.sectors.get_mut(lba as usize).ok_or(Io::Bounds)? = *bytes;
        Ok(())
    }

    fn flush(&mut self) -> Result<(), Io> { Ok(()) }
}

pub fn package(
    app_id: &str,
    app_version: [u16; 3],
    capability_id: &str,
    permissions: &[&str],
    side_effect_flags: u16,
    abi_min: u16,
    abi_max: u16,
    input_schema: &str,
    input_schema_version: u16,
    output_schema: &str,
    output_schema_version: u16,
) -> Vec<u8> {
    let capabilities = [CapabilityManifest {
        id: capability_id,
        input_schema,
        input_schema_version,
        output_schema,
        output_schema_version,
        requested_permissions: permissions,
        side_effect_flags,
    }];
    let manifest = PackageManifest {
        app_id,
        app_version,
        abi_min,
        abi_max,
        manifest_schema_version: 1,
        capabilities: &capabilities,
    };
    build_signed_package(&manifest, VALID_ELF, TEST_KEY_ID, &test_key()).unwrap()
}

fn test_key() -> [u8; 32] {
    let mut key = [0; 32];
    for (index, pair) in TEST_KEY_HEX.trim().as_bytes().chunks_exact(2).enumerate() {
        let nibble = |byte: u8| match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            _ => panic!("bad test-key fixture"),
        };
        key[index] = (nibble(pair[0]) << 4) | nibble(pair[1]);
    }
    key
}

pub fn install<P: PackageInstallPolicy>(
    store: &mut PackageStore<'_, MemoryDisk>,
    app_id: &str,
    bytes: &[u8],
    policy: &P,
) -> Result<u64, StoreError> {
    let app_id = aios::package_store::AppId::parse(app_id)?;
    let token = store.begin_install(INSTALLER, app_id, bytes.len() as u32)?;
    for (index, chunk) in bytes.chunks(MAX_INSTALL_CHUNK).enumerate() {
        store.write_chunk(INSTALLER, token, (index * MAX_INSTALL_CHUNK) as u32, chunk)?;
    }
    store.commit_install(
        INSTALLER,
        token,
        &aios::package_signature::TrustStore::test_store(),
        policy,
    )
}

#[allow(dead_code)]
pub fn install_view(bytes: &[u8]) -> PackageView<'_> {
    PackageView::parse(bytes).unwrap()
}

pub fn scratch() -> Box<[u8; MAX_PACKAGE_BYTES]> { Box::new([0; MAX_PACKAGE_BYTES]) }
