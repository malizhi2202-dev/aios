use aios::block::{BlockRead, BlockWrite, Error as Io, SECTOR};
use aios::package_builder::{build_signed_package, CapabilityManifest, PackageManifest};
use aios::package_format::{PackageView, MAX_PACKAGE_BYTES};
use aios::package_signature::{TrustStore, TEST_KEY_ID};
use aios::package_store::{AppId, PackageInstallPolicy, PackageStore, StoreError, TaskIdentity, MAX_INSTALL_CHUNK};

const INSTALLER: TaskIdentity = 7;
const TEST_KEY_HEX: &str = include_str!("fixtures/test-signing-key.hex");
const VALID_ELF: &[u8] = include_bytes!("../dist/user-check.elf");

#[derive(Clone, Copy)]
enum FlushEffect {
    Lose,
    Persist,
    TearPrefix(usize),
}

struct CrashDisk {
    durable: Vec<[u8; SECTOR]>,
    pending: Vec<(u64, [u8; SECTOR])>,
    writes: usize,
    flushes: usize,
    fail_flush_at: Option<usize>,
    flush_effect: FlushEffect,
}

impl CrashDisk {
    fn new() -> Self {
        Self {
            durable: vec![[0; SECTOR]; 8192],
            pending: Vec::new(),
            writes: 0,
            flushes: 0,
            fail_flush_at: None,
            flush_effect: FlushEffect::Lose,
        }
    }

    fn reboot(&mut self) {
        self.pending.clear();
        self.writes = 0;
        self.flushes = 0;
        self.fail_flush_at = None;
    }

    fn persist_all(&mut self) {
        for (lba, sector) in self.pending.drain(..) {
            self.durable[lba as usize] = sector;
        }
    }

    fn persist_torn_prefix(&mut self, bytes: usize) {
        let mut pending = core::mem::take(&mut self.pending);
        if let Some((lba, sector)) = pending.pop() {
            for (earlier_lba, earlier_sector) in pending {
                self.durable[earlier_lba as usize] = earlier_sector;
            }
            self.durable[lba as usize][..bytes.min(SECTOR)].copy_from_slice(&sector[..bytes.min(SECTOR)]);
        }
    }
}

impl BlockRead for CrashDisk {
    fn sectors(&self) -> u64 { self.durable.len() as u64 }

    fn read_sector(&mut self, lba: u64, out: &mut [u8; SECTOR]) -> Result<(), Io> {
        if let Some((_, sector)) = self.pending.iter().rev().find(|(pending_lba, _)| *pending_lba == lba) {
            *out = *sector;
        } else {
            *out = *self.durable.get(lba as usize).ok_or(Io::Bounds)?;
        }
        Ok(())
    }
}

impl BlockWrite for CrashDisk {
    fn write_sector(&mut self, lba: u64, bytes: &[u8; SECTOR]) -> Result<(), Io> {
        self.writes += 1;
        if lba >= self.sectors() { return Err(Io::Bounds); }
        self.pending.push((lba, *bytes));
        Ok(())
    }

    fn flush(&mut self) -> Result<(), Io> {
        self.flushes += 1;
        if self.fail_flush_at == Some(self.flushes) {
            match self.flush_effect {
                FlushEffect::Lose => self.pending.clear(),
                FlushEffect::Persist => self.persist_all(),
                FlushEffect::TearPrefix(bytes) => self.persist_torn_prefix(bytes),
            }
            return Err(Io::Timeout);
        }
        self.persist_all();
        Ok(())
    }
}

struct AllowTestPermissions;
impl PackageInstallPolicy for AllowTestPermissions {
    fn authorize(&self, _package: &PackageView<'_>) -> Result<(), StoreError> { Ok(()) }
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

fn package(version: [u16; 3]) -> Vec<u8> {
    let requested_permissions = ["device.log"];
    let capabilities = [CapabilityManifest {
        id: "crash.v1",
        input_schema: "text.v1",
        input_schema_version: 1,
        output_schema: "text.v1",
        output_schema_version: 1,
        requested_permissions: &requested_permissions,
        side_effect_flags: 1,
    }];
    let manifest = PackageManifest {
        app_id: "org.example.crash",
        app_version: version,
        abi_min: 1,
        abi_max: 1,
        manifest_schema_version: 1,
        capabilities: &capabilities,
    };
    build_signed_package(&manifest, VALID_ELF, TEST_KEY_ID, &test_key()).unwrap()
}

fn install(disk: &mut CrashDisk, scratch: &mut [u8; MAX_PACKAGE_BYTES], bytes: &[u8]) -> Result<u64, StoreError> {
    let mut store = PackageStore::new(disk, INSTALLER, scratch).unwrap();
    let app_id = AppId::parse("org.example.crash").unwrap();
    let token = store.begin_install(INSTALLER, app_id, bytes.len() as u32)?;
    for (index, chunk) in bytes.chunks(MAX_INSTALL_CHUNK).enumerate() {
        store.write_chunk(INSTALLER, token, (index * MAX_INSTALL_CHUNK) as u32, chunk)?;
    }
    store.commit_install(INSTALLER, token, &TrustStore::test_store(), &AllowTestPermissions)
}

fn recovered_version(disk: &mut CrashDisk, scratch: &mut [u8; MAX_PACKAGE_BYTES]) -> [u16; 3] {
    let mut store = PackageStore::new(disk, INSTALLER, scratch).unwrap();
    let installed = store.list_installed(INSTALLER).unwrap();
    assert_eq!(installed.len(), 1);
    installed.iter().next().unwrap().version
}

#[test]
fn failed_data_flush_never_publishes_the_replacement_after_power_loss() {
    let first = package([1, 0, 0]);
    let replacement = package([2, 0, 0]);
    for effect in [FlushEffect::Lose, FlushEffect::Persist, FlushEffect::TearPrefix(173)] {
        let mut disk = CrashDisk::new();
        let mut scratch = Box::new([0; MAX_PACKAGE_BYTES]);
        install(&mut disk, &mut scratch, &first).unwrap();
        disk.reboot();
        disk.fail_flush_at = Some(1);
        disk.flush_effect = effect;
        assert_eq!(install(&mut disk, &mut scratch, &replacement), Err(StoreError::Uncertain(Io::Timeout)));
        disk.reboot();
        assert_eq!(recovered_version(&mut disk, &mut scratch), [1, 0, 0]);
    }
}

#[test]
fn failed_catalogue_flush_recovers_old_or_fully_committed_generation() {
    let first = package([1, 0, 0]);
    let replacement = package([2, 0, 0]);
    for (effect, expected) in [
        (FlushEffect::Lose, [1, 0, 0]),
        (FlushEffect::TearPrefix(1), [1, 0, 0]),
        (FlushEffect::TearPrefix(173), [1, 0, 0]),
        (FlushEffect::TearPrefix(SECTOR - 1), [1, 0, 0]),
        (FlushEffect::Persist, [2, 0, 0]),
    ] {
        let mut disk = CrashDisk::new();
        let mut scratch = Box::new([0; MAX_PACKAGE_BYTES]);
        install(&mut disk, &mut scratch, &first).unwrap();
        disk.reboot();
        disk.fail_flush_at = Some(2);
        disk.flush_effect = effect;
        assert_eq!(install(&mut disk, &mut scratch, &replacement), Err(StoreError::Uncertain(Io::Timeout)));
        disk.reboot();
        assert_eq!(recovered_version(&mut disk, &mut scratch), expected);
    }
}
