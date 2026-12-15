use aios::block::{BlockRead, BlockWrite, Error as Io, SECTOR};
use aios::package_builder::{build_signed_package, CapabilityManifest, PackageManifest};
use aios::package_format::MAX_PACKAGE_BYTES;
use aios::package_signature::{SignatureError, TrustStore, TEST_KEY_ID};
use aios::package_store::{
    AppId, PackageInstallPolicy, PackageStore, StoreError, TaskIdentity,
    MAX_INSTALL_CHUNK, PACKAGE_REGION_FIRST_LBA, PACKAGE_REGION_SECTORS,
};

const INSTALLER: TaskIdentity = 7;
const TEST_KEY_HEX: &str = include_str!("fixtures/test-signing-key.hex");
const VALID_ELF: &[u8] = include_bytes!("../dist/user-check.elf");

struct MemoryDisk {
    sectors: Vec<[u8; SECTOR]>,
    reads: usize,
    writes: usize,
    flushes: usize,
    fail_write_at: Option<usize>,
    tear_write_at: Option<usize>,
    fail_flush_at: Option<usize>,
}

impl MemoryDisk {
    fn new() -> Self {
        Self {
            sectors: vec![[0; SECTOR]; 8192],
            reads: 0,
            writes: 0,
            flushes: 0,
            fail_write_at: None,
            tear_write_at: None,
            fail_flush_at: None,
        }
    }
}

impl BlockRead for MemoryDisk {
    fn sectors(&self) -> u64 { self.sectors.len() as u64 }

    fn read_sector(&mut self, lba: u64, out: &mut [u8; SECTOR]) -> Result<(), Io> {
        self.reads += 1;
        *out = *self.sectors.get(lba as usize).ok_or(Io::Bounds)?;
        Ok(())
    }
}

impl BlockWrite for MemoryDisk {
    fn write_sector(&mut self, lba: u64, bytes: &[u8; SECTOR]) -> Result<(), Io> {
        self.writes += 1;
        if self.fail_write_at == Some(self.writes) { return Err(Io::Device); }
        let target = self.sectors.get_mut(lba as usize).ok_or(Io::Bounds)?;
        if self.tear_write_at == Some(self.writes) {
            target[..173].copy_from_slice(&bytes[..173]);
            return Err(Io::Device);
        }
        *target = *bytes;
        Ok(())
    }

    fn flush(&mut self) -> Result<(), Io> {
        self.flushes += 1;
        if self.fail_flush_at == Some(self.flushes) { Err(Io::Timeout) } else { Ok(()) }
    }
}

struct AllowTestPermissions;
impl PackageInstallPolicy for AllowTestPermissions {
    fn authorize(&self, _package: &aios::package_format::PackageView<'_>) -> Result<(), StoreError> {
        Ok(())
    }
}

fn test_key() -> [u8; 32] {
    let text = TEST_KEY_HEX.trim().as_bytes();
    let mut key = [0; 32];
    for (index, pair) in text.chunks_exact(2).enumerate() {
        let nibble = |byte: u8| match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            _ => panic!("bad test-key fixture"),
        };
        key[index] = (nibble(pair[0]) << 4) | nibble(pair[1]);
    }
    key
}

fn package(app_id: &str, version: [u16; 3], elf: &[u8], capability_id: &str) -> Vec<u8> {
    let requested_permissions = ["device.log"];
    let capabilities = [CapabilityManifest {
        id: capability_id,
        input_schema: "text.v1",
        input_schema_version: 1,
        output_schema: "text.v1",
        output_schema_version: 1,
        requested_permissions: &requested_permissions,
        side_effect_flags: 1,
    }];
    let manifest = PackageManifest {
        app_id,
        app_version: version,
        abi_min: 1,
        abi_max: 1,
        manifest_schema_version: 1,
        capabilities: &capabilities,
    };
    build_signed_package(&manifest, elf, TEST_KEY_ID, &test_key()).unwrap()
}

fn write_package(store: &mut PackageStore<'_, MemoryDisk>, id: &str, bytes: &[u8]) -> Result<u64, StoreError> {
    let app_id = AppId::parse(id)?;
    let token = store.begin_install(INSTALLER, app_id, bytes.len() as u32)?;
    for (index, chunk) in bytes.chunks(MAX_INSTALL_CHUNK).enumerate() {
        store.write_chunk(INSTALLER, token, (index * MAX_INSTALL_CHUNK) as u32, chunk)?;
    }
    store.commit_install(INSTALLER, token, &TrustStore::test_store(), &AllowTestPermissions)
}

fn open_store<'a>(disk: &'a mut MemoryDisk, scratch: &'a mut [u8; MAX_PACKAGE_BYTES]) -> PackageStore<'a, MemoryDisk> {
    PackageStore::new(disk, INSTALLER, scratch).unwrap()
}

#[test]
fn rejects_untrusted_installer_before_any_device_io() {
    let mut disk = MemoryDisk::new();
    let mut scratch = Box::new([0; MAX_PACKAGE_BYTES]);
    let mut store = open_store(&mut disk, &mut scratch);
    let app = AppId::parse("org.example.denied").unwrap();
    assert_eq!(store.begin_install(INSTALLER + 1, app, 64), Err(StoreError::Denied));
    assert_eq!(store.list_installed(INSTALLER + 1).unwrap_err(), StoreError::Denied);
    drop(store);
    assert_eq!((disk.reads, disk.writes, disk.flushes), (0, 0, 0));
}

#[test]
fn enforces_chunk_bounds_order_and_no_visibility_before_commit() {
    let bytes = package("org.example.chunks", [1, 0, 0], VALID_ELF, "chunks.v1");
    let mut disk = MemoryDisk::new();
    let mut scratch = Box::new([0; MAX_PACKAGE_BYTES]);
    let mut store = open_store(&mut disk, &mut scratch);
    let app = AppId::parse("org.example.chunks").unwrap();
    let token = store.begin_install(INSTALLER, app, bytes.len() as u32).unwrap();
    assert_eq!(store.write_chunk(INSTALLER, token, 0, &bytes[..MAX_INSTALL_CHUNK + 1]), Err(StoreError::ChunkTooLarge));
    assert_eq!(store.write_chunk(INSTALLER, token, 0, &bytes[..512]), Ok(()));
    assert_eq!(store.write_chunk(INSTALLER, token, 0, &bytes[..1]), Err(StoreError::OutOfOrder));
    assert_eq!(store.write_chunk(INSTALLER, token, 1024, &bytes[512..1024]), Err(StoreError::OutOfOrder));
    assert_eq!(store.write_chunk(INSTALLER, token, 256, &bytes[512..768]), Err(StoreError::OutOfOrder));
    assert_eq!(store.list_installed(INSTALLER).unwrap().len(), 0);
    let mut offset = 512;
    while offset < bytes.len() {
        let end = (offset + MAX_INSTALL_CHUNK).min(bytes.len());
        store.write_chunk(INSTALLER, token, offset as u32, &bytes[offset..end]).unwrap();
        offset = end;
    }
    store.commit_install(INSTALLER, token, &TrustStore::test_store(), &AllowTestPermissions).unwrap();
    let installed = store.list_installed(INSTALLER).unwrap();
    assert_eq!(installed.len(), 1);
    assert_eq!(installed.iter().next().unwrap().app_id.as_str(), "org.example.chunks");
}

#[test]
fn requires_package_identity_to_match_the_install_request() {
    let bytes = package("org.example.real", [1, 0, 0], VALID_ELF, "real.v1");
    let mut disk = MemoryDisk::new();
    let mut scratch = Box::new([0; MAX_PACKAGE_BYTES]);
    let mut store = open_store(&mut disk, &mut scratch);
    let wrong_id = AppId::parse("org.example.claimed").unwrap();
    let token = store.begin_install(INSTALLER, wrong_id, bytes.len() as u32).unwrap();
    for (index, chunk) in bytes.chunks(MAX_INSTALL_CHUNK).enumerate() {
        store.write_chunk(INSTALLER, token, (index * MAX_INSTALL_CHUNK) as u32, chunk).unwrap();
    }
    assert_eq!(
        store.commit_install(INSTALLER, token, &TrustStore::test_store(), &AllowTestPermissions),
        Err(StoreError::AppIdMismatch),
    );
    assert_eq!(store.list_installed(INSTALLER).unwrap().len(), 0);
}

#[test]
fn incremental_install_replacement_uninstall_and_restart_preserve_peer_packages() {
    let first = package("org.example.first", [1, 0, 0], VALID_ELF, "first.v1");
    let second = package("org.example.second", [1, 0, 0], VALID_ELF, "second.v1");
    let replacement = package("org.example.first", [2, 0, 0], VALID_ELF, "first.v2");
    let mut disk = MemoryDisk::new();
    let before = disk.sectors.clone();
    let mut scratch = Box::new([0; MAX_PACKAGE_BYTES]);
    let peer_before = disk.sectors[PACKAGE_REGION_FIRST_LBA as usize + PACKAGE_REGION_SECTORS as usize..].to_vec();
    let first_generation;
    {
        let mut store = open_store(&mut disk, &mut scratch);
        first_generation = write_package(&mut store, "org.example.first", &first).unwrap();
        let app = AppId::parse("org.example.second").unwrap();
        let token = store.begin_install(INSTALLER, app, second.len() as u32).unwrap();
        let first_chunk = &second[..MAX_INSTALL_CHUNK];
        store.write_chunk(INSTALLER, token, 0, first_chunk).unwrap();
        let staged = store.list_installed(INSTALLER).unwrap();
        assert_eq!(staged.len(), 1);
        assert_eq!(staged.iter().next().unwrap().app_id.as_str(), "org.example.first");
        for (index, chunk) in second[MAX_INSTALL_CHUNK..].chunks(MAX_INSTALL_CHUNK).enumerate() {
            let offset = MAX_INSTALL_CHUNK + index * MAX_INSTALL_CHUNK;
            store.write_chunk(INSTALLER, token, offset as u32, chunk).unwrap();
        }
        let second_generation = store.commit_install(INSTALLER, token, &TrustStore::test_store(), &AllowTestPermissions).unwrap();
        assert_eq!(second_generation, first_generation + 1);
        let installed = store.list_installed(INSTALLER).unwrap();
        assert_eq!(installed.len(), 2);
        let names: Vec<_> = installed.iter().map(|entry| entry.app_id.as_str()).collect();
        assert_eq!(names, ["org.example.first", "org.example.second"]);

        let replacement_generation = write_package(&mut store, "org.example.first", &replacement).unwrap();
        assert_eq!(replacement_generation, second_generation + 1);
        let installed = store.list_installed(INSTALLER).unwrap();
        assert_eq!(installed.len(), 2);
        assert_eq!(installed.iter().find(|entry| entry.app_id.as_str() == "org.example.first").unwrap().version, [2, 0, 0]);
        assert_eq!(store.uninstall(INSTALLER, AppId::parse("org.example.first").unwrap()).unwrap(), replacement_generation + 1);
        let only_peer = store.list_installed(INSTALLER).unwrap();
        assert_eq!(only_peer.len(), 1);
        assert_eq!(only_peer.iter().next().unwrap().app_id.as_str(), "org.example.second");
        {
            let opened = store.open_installed(INSTALLER, AppId::parse("org.example.second").unwrap()).unwrap();
            assert_eq!(opened.app_id, "org.example.second");
            assert_eq!(opened.app_version, [1, 0, 0]);
        }
    }
    assert_eq!(disk.sectors[..PACKAGE_REGION_FIRST_LBA as usize], before[..PACKAGE_REGION_FIRST_LBA as usize]);
    assert_eq!(disk.sectors[PACKAGE_REGION_FIRST_LBA as usize + PACKAGE_REGION_SECTORS as usize..], peer_before);
    assert_eq!(disk.sectors[2304..], before[2304..]);
    let mut restarted = open_store(&mut disk, &mut scratch);
    let recovered = restarted.list_installed(INSTALLER).unwrap();
    assert_eq!(recovered.len(), 1);
    assert_eq!(recovered.iter().next().unwrap().app_id.as_str(), "org.example.second");
}

#[test]
fn two_maximum_size_packages_fit_one_bank_without_touching_neighbors() {
    let overhead = 48 + 78 + 167 + 64;
    let elf_len = MAX_PACKAGE_BYTES - overhead;
    let mut elf_a = vec![0; elf_len];
    let mut elf_b = vec![0; elf_len];
    elf_a[..VALID_ELF.len()].copy_from_slice(VALID_ELF);
    elf_b[..VALID_ELF.len()].copy_from_slice(VALID_ELF);
    elf_b[VALID_ELF.len()] = 0x42;
    let first = package("org.example.maxa", [1, 0, 0], &elf_a, "maxa.v1");
    let second = package("org.example.maxb", [1, 0, 0], &elf_b, "maxb.v1");
    assert_eq!(first.len(), MAX_PACKAGE_BYTES);
    assert_eq!(second.len(), MAX_PACKAGE_BYTES);

    let mut disk = MemoryDisk::new();
    let before = disk.sectors.clone();
    let mut scratch = Box::new([0; MAX_PACKAGE_BYTES]);
    let mut store = open_store(&mut disk, &mut scratch);
    write_package(&mut store, "org.example.maxa", &first).unwrap();
    write_package(&mut store, "org.example.maxb", &second).unwrap();
    let installed = store.list_installed(INSTALLER).unwrap();
    assert_eq!(installed.len(), 2);
    assert_eq!(installed.iter().map(|entry| entry.sectors as usize).sum::<usize>(), 960);
    drop(store);
    assert_eq!(disk.sectors[..PACKAGE_REGION_FIRST_LBA as usize], before[..PACKAGE_REGION_FIRST_LBA as usize]);
    assert_eq!(disk.sectors[2304..], before[2304..]);
}

#[test]
fn rejects_missing_chunks_and_invalid_signatures_without_publishing() {
    let mut bytes = package("org.example.partial", [1, 0, 0], VALID_ELF, "partial.v1");
    let mut disk = MemoryDisk::new();
    let mut scratch = Box::new([0; MAX_PACKAGE_BYTES]);
    let mut store = open_store(&mut disk, &mut scratch);
    let app = AppId::parse("org.example.partial").unwrap();
    let token = store.begin_install(INSTALLER, app, bytes.len() as u32).unwrap();
    store.write_chunk(INSTALLER, token, 0, &bytes[..1024]).unwrap();
    assert_eq!(
        store.commit_install(INSTALLER, token, &TrustStore::test_store(), &AllowTestPermissions),
        Err(StoreError::Incomplete),
    );
    store.abort_install(INSTALLER, token).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x80;
    let token = store.begin_install(INSTALLER, app, bytes.len() as u32).unwrap();
    for (index, chunk) in bytes.chunks(MAX_INSTALL_CHUNK).enumerate() {
        store.write_chunk(INSTALLER, token, (index * MAX_INSTALL_CHUNK) as u32, chunk).unwrap();
    }
    assert!(matches!(
        store.commit_install(INSTALLER, token, &TrustStore::test_store(), &AllowTestPermissions),
        Err(StoreError::Signature(SignatureError::InvalidSignature))
    ));
    assert_eq!(store.list_installed(INSTALLER).unwrap().len(), 0);
}

#[test]
fn torn_first_catalogue_write_recovers_the_preinstall_empty_state() {
    let bytes = package("org.example.firstboot", [1, 0, 0], VALID_ELF, "firstboot.v1");
    let mut probe = MemoryDisk::new();
    let mut scratch = Box::new([0; MAX_PACKAGE_BYTES]);
    write_package(&mut open_store(&mut probe, &mut scratch), "org.example.firstboot", &bytes).unwrap();
    let manifest_write = probe.writes;
    assert!(manifest_write > 1);

    let mut disk = MemoryDisk { tear_write_at: Some(manifest_write), ..MemoryDisk::new() };
    let mut scratch = Box::new([0; MAX_PACKAGE_BYTES]);
    assert_eq!(
        write_package(&mut open_store(&mut disk, &mut scratch), "org.example.firstboot", &bytes),
        Err(StoreError::Io(Io::Device)),
    );
    disk.tear_write_at = None;
    let mut recovered = open_store(&mut disk, &mut scratch);
    assert_eq!(recovered.list_installed(INSTALLER).unwrap().len(), 0);
}

#[test]
fn every_replacement_write_and_flush_cut_recovers_a_complete_generation() {
    let first = package("org.example.faults", [1, 0, 0], VALID_ELF, "faults.v1");
    let replacement = package("org.example.faults", [2, 0, 0], VALID_ELF, "faults.v2");
    let mut baseline = MemoryDisk::new();
    let mut scratch = Box::new([0; MAX_PACKAGE_BYTES]);
    write_package(&mut open_store(&mut baseline, &mut scratch), "org.example.faults", &first).unwrap();
    let baseline_sectors = baseline.sectors.clone();

    let mut probe = MemoryDisk { sectors: baseline_sectors.clone(), ..MemoryDisk::new() };
    write_package(&mut open_store(&mut probe, &mut scratch), "org.example.faults", &replacement).unwrap();
    let write_count = probe.writes;
    let flush_count = probe.flushes;
    assert!(write_count > 1);
    assert_eq!(flush_count, 2);

    for cut in 1..=write_count {
        for tear in [false, true] {
            let mut disk = MemoryDisk {
                sectors: baseline_sectors.clone(),
                fail_write_at: (!tear).then_some(cut),
                tear_write_at: tear.then_some(cut),
                ..MemoryDisk::new()
            };
            let mut scratch = Box::new([0; MAX_PACKAGE_BYTES]);
            let mut store = open_store(&mut disk, &mut scratch);
            assert!(
                write_package(&mut store, "org.example.faults", &replacement).is_err(),
                "write cut {cut}, tear={tear} unexpectedly succeeded",
            );
            assert_eq!(store.list_installed(INSTALLER).unwrap_err(), StoreError::NeedsReset);
            drop(store);

            disk.fail_write_at = None;
            disk.tear_write_at = None;
            let mut restarted = open_store(&mut disk, &mut scratch);
            let installed = restarted.list_installed(INSTALLER).unwrap();
            assert_eq!(installed.len(), 1, "write cut {cut}, tear={tear}");
            assert_eq!(installed.iter().next().unwrap().version, [1, 0, 0], "write cut {cut}, tear={tear}");
        }
    }

    for cut in 1..=flush_count {
        let mut disk = MemoryDisk {
            sectors: baseline_sectors.clone(),
            fail_flush_at: Some(cut),
            ..MemoryDisk::new()
        };
        let mut scratch = Box::new([0; MAX_PACKAGE_BYTES]);
        let mut store = open_store(&mut disk, &mut scratch);
        assert_eq!(
            write_package(&mut store, "org.example.faults", &replacement),
            Err(StoreError::Uncertain(Io::Timeout)),
            "flush cut {cut}",
        );
        assert_eq!(store.list_installed(INSTALLER).unwrap_err(), StoreError::NeedsReset);
        drop(store);

        disk.fail_flush_at = None;
        let mut restarted = open_store(&mut disk, &mut scratch);
        let installed = restarted.list_installed(INSTALLER).unwrap();
        assert_eq!(installed.len(), 1, "flush cut {cut}");
        let version = installed.iter().next().unwrap().version;
        assert!(version == [1, 0, 0] || version == [2, 0, 0], "flush cut {cut}: {version:?}");
    }
}

#[test]
fn incomplete_transfer_is_invisible_after_cold_restart() {
    let first = package("org.example.restart", [1, 0, 0], VALID_ELF, "restart.v1");
    let unfinished = package("org.example.restart", [2, 0, 0], VALID_ELF, "restart.v2");
    let mut disk = MemoryDisk::new();
    let mut scratch = Box::new([0; MAX_PACKAGE_BYTES]);
    write_package(&mut open_store(&mut disk, &mut scratch), "org.example.restart", &first).unwrap();
    {
        let mut store = open_store(&mut disk, &mut scratch);
        let token = store.begin_install(
            INSTALLER,
            AppId::parse("org.example.restart").unwrap(),
            unfinished.len() as u32,
        ).unwrap();
        store.write_chunk(INSTALLER, token, 0, &unfinished[..MAX_INSTALL_CHUNK]).unwrap();
    }
    let mut restarted = open_store(&mut disk, &mut scratch);
    let installed = restarted.list_installed(INSTALLER).unwrap();
    assert_eq!(installed.len(), 1);
    assert_eq!(installed.iter().next().unwrap().version, [1, 0, 0]);
}

#[test]
fn corrupt_latest_package_bytes_do_not_fall_back_to_an_older_generation() {
    let first = package("org.example.integrity", [1, 0, 0], VALID_ELF, "integrity.v1");
    let replacement = package("org.example.integrity", [2, 0, 0], VALID_ELF, "integrity.v2");
    let mut disk = MemoryDisk::new();
    let mut scratch = Box::new([0; MAX_PACKAGE_BYTES]);
    write_package(&mut open_store(&mut disk, &mut scratch), "org.example.integrity", &first).unwrap();
    write_package(&mut open_store(&mut disk, &mut scratch), "org.example.integrity", &replacement).unwrap();

    // Generation 2 is committed in bank 1, whose first payload sector is LBA 1281.
    disk.sectors[1281][0] ^= 1;
    let mut recovered = open_store(&mut disk, &mut scratch);
    assert_eq!(recovered.list_installed(INSTALLER).unwrap_err(), StoreError::Corrupt);
}
