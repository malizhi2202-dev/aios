//! System-owned, dual-bank package storage over the dedicated M2.3 disk range.

use crate::block::{BlockWrite, Error as DeviceError, SECTOR};
use crate::elf::Image;
use crate::package_format::{PackageError, PackageView, MAX_PACKAGE_BYTES};
use crate::package_signature::{SignatureError, TrustStore};
use sha2::{Digest, Sha256};

pub const PACKAGE_REGION_FIRST_LBA: u64 = 256;
pub const PACKAGE_REGION_SECTORS: u64 = 2048;
pub const MAX_INSTALL_CHUNK: usize = 2048;
pub type TaskIdentity = u64;

const BANK_COUNT: usize = 2;
const BANK_SECTORS: u64 = PACKAGE_REGION_SECTORS / BANK_COUNT as u64;
const BANK_DATA_SECTORS: u16 = (BANK_SECTORS - 1) as u16;
const MAX_INSTALLED: usize = 2;
const MANIFEST_MAGIC: &[u8; 8] = b"AIOSPKS1";
const MANIFEST_HEADER: usize = 32;
const ENTRY_SIZE: usize = 80;
const MANIFEST_CRC: usize = SECTOR - 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppId {
    bytes: [u8; 32],
    len: u8,
}

impl AppId {
    pub fn parse(value: &str) -> Result<Self, StoreError> {
        let input = value.as_bytes();
        if input.is_empty()
            || input.len() > 32
            || !input.iter().copied().all(valid_id_byte)
            || !input[0].is_ascii_lowercase() && !input[0].is_ascii_digit()
            || !input[input.len() - 1].is_ascii_lowercase() && !input[input.len() - 1].is_ascii_digit()
        {
            return Err(StoreError::InvalidAppId);
        }
        let mut bytes = [0; 32];
        bytes[..input.len()].copy_from_slice(input);
        Ok(Self { bytes, len: input.len() as u8 })
    }

    fn decode(len: u8, bytes: &[u8; 32]) -> Result<Self, StoreError> {
        let len = usize::from(len);
        if len == 0 || len > 32 || bytes[len..].iter().any(|byte| *byte != 0) {
            return Err(StoreError::Corrupt);
        }
        let value = core::str::from_utf8(&bytes[..len]).map_err(|_| StoreError::Corrupt)?;
        let app_id = Self::parse(value).map_err(|_| StoreError::Corrupt)?;
        if app_id.len as usize != len || app_id.bytes != *bytes {
            return Err(StoreError::Corrupt);
        }
        Ok(app_id)
    }

    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..usize::from(self.len)]).expect("AppId validated on construction")
    }
}

fn valid_id_byte(byte: u8) -> bool {
    byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'.' | b'_' | b'-')
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreError {
    Layout,
    Denied,
    InvalidAppId,
    InvalidLength,
    ChunkTooLarge,
    OutOfOrder,
    Busy,
    BadToken,
    Incomplete,
    AppIdMismatch,
    NoSpace,
    TooManyPackages,
    NotFound,
    Corrupt,
    InvalidPackage(PackageError),
    InvalidElf,
    NeedsReset,
    SequenceExhausted,
    Io(DeviceError),
    Uncertain(DeviceError),
    Signature(SignatureError),
    PolicyDenied,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstallToken(u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstalledPackage {
    pub app_id: AppId,
    pub version: [u16; 3],
    pub length: u32,
    pub start_sector: u16,
    pub sectors: u16,
    pub sha256: [u8; 32],
}

const EMPTY_APP_ID: AppId = AppId { bytes: [0; 32], len: 0 };
const EMPTY_PACKAGE: InstalledPackage = InstalledPackage {
    app_id: EMPTY_APP_ID,
    version: [0; 3],
    length: 0,
    start_sector: 0,
    sectors: 0,
    sha256: [0; 32],
};

#[derive(Debug, Clone, Copy)]
pub struct InstalledPackages {
    generation: u64,
    entries: [InstalledPackage; MAX_INSTALLED],
    count: usize,
}

impl InstalledPackages {
    pub fn generation(&self) -> u64 { self.generation }
    pub fn len(&self) -> usize { self.count }
    pub fn is_empty(&self) -> bool { self.count == 0 }
    pub fn iter(&self) -> impl Iterator<Item = &InstalledPackage> { self.entries[..self.count].iter() }
}

#[derive(Clone, Copy)]
struct Catalogue {
    generation: u64,
    bank: usize,
    entries: [InstalledPackage; MAX_INSTALLED],
    count: usize,
}

impl Catalogue {
    const fn empty(bank: usize) -> Self {
        Self { generation: 0, bank, entries: [EMPTY_PACKAGE; MAX_INSTALLED], count: 0 }
    }

    fn next_sector(&self) -> Result<u16, StoreError> {
        self.entries[..self.count].iter().try_fold(0u16, |next, item| {
            next.checked_add(item.sectors).ok_or(StoreError::NoSpace)
        })
    }

    fn find(&self, app_id: AppId) -> Option<usize> {
        self.entries[..self.count].iter().position(|entry| entry.app_id == app_id)
    }
}

#[derive(Clone, Copy)]
struct PendingInstall {
    token: InstallToken,
    app_id: AppId,
    total_len: u32,
    written: u32,
    start_sector: u16,
    sectors: u16,
    next_catalogue: Catalogue,
}

pub trait PackageInstallPolicy {
    fn authorize(&self, package: &PackageView<'_>) -> Result<(), StoreError>;
}

pub struct PackageStore<'a, D> {
    device: &'a mut D,
    installer: TaskIdentity,
    scratch: &'a mut [u8; MAX_PACKAGE_BYTES],
    pending: Option<PendingInstall>,
    next_token: u64,
    needs_reset: bool,
}

impl<'a, D: BlockWrite> PackageStore<'a, D> {
    pub fn new(
        device: &'a mut D,
        installer: TaskIdentity,
        scratch: &'a mut [u8; MAX_PACKAGE_BYTES],
    ) -> Result<Self, StoreError> {
        let end = PACKAGE_REGION_FIRST_LBA
            .checked_add(PACKAGE_REGION_SECTORS)
            .ok_or(StoreError::Layout)?;
        if installer == 0 || end > device.sectors() {
            return Err(StoreError::Layout);
        }
        Ok(Self {
            device,
            installer,
            scratch,
            pending: None,
            next_token: 1,
            needs_reset: false,
        })
    }

    fn authorize(&self, caller: TaskIdentity) -> Result<(), StoreError> {
        if caller == 0 || caller != self.installer {
            return Err(StoreError::Denied);
        }
        if self.needs_reset {
            return Err(StoreError::NeedsReset);
        }
        Ok(())
    }

    pub(crate) fn trusted_installer_identity(&self) -> TaskIdentity {
        self.installer
    }

    fn bank_base(bank: usize) -> u64 {
        PACKAGE_REGION_FIRST_LBA + bank as u64 * BANK_SECTORS
    }

    fn data_lba(bank: usize, sector: u16) -> u64 {
        Self::bank_base(bank) + 1 + u64::from(sector)
    }

    fn write_block(&mut self, lba: u64, block: &[u8; SECTOR]) -> Result<(), StoreError> {
        self.device.write_sector(lba, block).map_err(|error| {
            self.needs_reset = true;
            StoreError::Io(error)
        })
    }

    fn flush(&mut self) -> Result<(), StoreError> {
        self.device.flush().map_err(|error| {
            self.needs_reset = true;
            StoreError::Uncertain(error)
        })
    }

    fn read_manifest(&mut self, bank: usize, block: &mut [u8; SECTOR]) -> Result<(), StoreError> {
        self.device.read_sector(Self::bank_base(bank), block).map_err(StoreError::Io)
    }

    fn load_catalogue(&mut self) -> Result<Catalogue, StoreError> {
        self.authorize(self.installer)?;
        let mut candidates = [None, None];
        for (bank, candidate) in candidates.iter_mut().enumerate() {
            let mut block = [0; SECTOR];
            self.read_manifest(bank, &mut block)?;
            if block.iter().all(|byte| *byte == 0) {
                *candidate = Some(Catalogue::empty(bank));
            } else if let Ok(decoded) = decode_catalogue(&block, bank) {
                *candidate = Some(decoded);
            } else if catalogue_crc_valid(&block) {
                // A complete, checksummed catalogue with invalid fields is
                // corruption; only an incomplete/torn target may fall back.
                return Err(StoreError::Corrupt);
            }
        }
        let catalogue = match (candidates[0], candidates[1]) {
            (None, None) => return Err(StoreError::Corrupt),
            (Some(left), None) => left,
            (None, Some(right)) => right,
            (Some(left), Some(right)) => {
                if left.generation == 0 && right.generation == 0 {
                    Catalogue::empty(1)
                } else {
                    if left.generation.abs_diff(right.generation) != 1 {
                        return Err(StoreError::Corrupt);
                    }
                    if left.generation > right.generation { left } else { right }
                }
            }
        };
        for entry in &catalogue.entries[..catalogue.count] {
            self.read_entry(catalogue.bank, entry)?;
        }
        Ok(catalogue)
    }

    fn read_entry(&mut self, bank: usize, entry: &InstalledPackage) -> Result<(), StoreError> {
        let length = entry.length as usize;
        if length == 0 || length > MAX_PACKAGE_BYTES {
            return Err(StoreError::Corrupt);
        }
        let mut remaining = length;
        let mut copied = 0usize;
        for sector in 0..entry.sectors {
            let mut block = [0; SECTOR];
            let lba = Self::data_lba(bank, entry.start_sector.checked_add(sector).ok_or(StoreError::Corrupt)?);
            self.device.read_sector(lba, &mut block).map_err(StoreError::Io)?;
            let used = remaining.min(SECTOR);
            self.scratch[copied..copied + used].copy_from_slice(&block[..used]);
            copied += used;
            remaining -= used;
        }
        if remaining != 0 || sha256(&self.scratch[..length]) != entry.sha256 {
            return Err(StoreError::Corrupt);
        }
        Ok(())
    }

    fn copy_forward(
        &mut self,
        old: Catalogue,
        target_bank: usize,
        excluded: Option<AppId>,
    ) -> Result<Catalogue, StoreError> {
        let generation = old.generation.checked_add(1).ok_or(StoreError::SequenceExhausted)?;
        let mut next = Catalogue {
            generation,
            bank: target_bank,
            entries: [EMPTY_PACKAGE; MAX_INSTALLED],
            count: 0,
        };
        let mut next_sector = 0u16;
        for entry in &old.entries[..old.count] {
            if Some(entry.app_id) == excluded {
                continue;
            }
            for source_sector in 0..entry.sectors {
                let source_lba = Self::data_lba(
                    old.bank,
                    entry.start_sector.checked_add(source_sector).ok_or(StoreError::Corrupt)?,
                );
                let mut block = [0; SECTOR];
                self.device.read_sector(source_lba, &mut block).map_err(StoreError::Io)?;
                let target_sector = next_sector.checked_add(source_sector).ok_or(StoreError::NoSpace)?;
                if target_sector >= BANK_DATA_SECTORS {
                    return Err(StoreError::NoSpace);
                }
                self.write_block(Self::data_lba(target_bank, target_sector), &block)?;
            }
            let mut copied = *entry;
            copied.start_sector = next_sector;
            next_sector = next_sector.checked_add(entry.sectors).ok_or(StoreError::NoSpace)?;
            next.entries[next.count] = copied;
            next.count += 1;
        }
        Ok(next)
    }

    fn zero_sectors(&mut self, bank: usize, start: u16, count: u16) -> Result<(), StoreError> {
        let blank = [0; SECTOR];
        for offset in 0..count {
            let sector = start.checked_add(offset).ok_or(StoreError::NoSpace)?;
            if sector >= BANK_DATA_SECTORS {
                return Err(StoreError::NoSpace);
            }
            self.write_block(Self::data_lba(bank, sector), &blank)?;
        }
        Ok(())
    }

    pub fn begin_install(
        &mut self,
        caller: TaskIdentity,
        app_id: AppId,
        total_len: u32,
    ) -> Result<InstallToken, StoreError> {
        self.authorize(caller)?;
        if self.pending.is_some() {
            return Err(StoreError::Busy);
        }
        if total_len == 0 || total_len as usize > MAX_PACKAGE_BYTES {
            return Err(StoreError::InvalidLength);
        }
        let token = InstallToken(self.next_token);
        let following_token = self.next_token.checked_add(1).ok_or(StoreError::SequenceExhausted)?;
        let old = self.load_catalogue()?;
        if old.find(app_id).is_none() && old.count == MAX_INSTALLED {
            return Err(StoreError::TooManyPackages);
        }
        let target_bank = 1 - old.bank;
        let mut preserved_sectors = 0u16;
        for entry in &old.entries[..old.count] {
            if entry.app_id != app_id {
                preserved_sectors = preserved_sectors.checked_add(entry.sectors).ok_or(StoreError::NoSpace)?;
            }
        }
        let sectors = total_len.div_ceil(SECTOR as u32) as u16;
        if u32::from(preserved_sectors) + u32::from(sectors) > u32::from(BANK_DATA_SECTORS) {
            return Err(StoreError::NoSpace);
        }

        let next = self.copy_forward(old, target_bank, Some(app_id))?;
        let start_sector = next.next_sector()?;
        self.zero_sectors(target_bank, start_sector, sectors)?;
        self.next_token = following_token;
        self.pending = Some(PendingInstall {
            token,
            app_id,
            total_len,
            written: 0,
            start_sector,
            sectors,
            next_catalogue: next,
        });
        Ok(token)
    }

    pub fn write_chunk(
        &mut self,
        caller: TaskIdentity,
        token: InstallToken,
        offset: u32,
        bytes: &[u8],
    ) -> Result<(), StoreError> {
        self.authorize(caller)?;
        let mut pending = self.pending.ok_or(StoreError::BadToken)?;
        if pending.token != token {
            return Err(StoreError::BadToken);
        }
        if bytes.is_empty() {
            return Err(StoreError::InvalidLength);
        }
        if bytes.len() > MAX_INSTALL_CHUNK {
            return Err(StoreError::ChunkTooLarge);
        }
        if offset != pending.written {
            return Err(StoreError::OutOfOrder);
        }
        let end = offset.checked_add(bytes.len() as u32).ok_or(StoreError::InvalidLength)?;
        if end > pending.total_len {
            return Err(StoreError::InvalidLength);
        }

        let mut done = 0usize;
        while done < bytes.len() {
            let package_offset = offset as usize + done;
            let relative_sector = package_offset / SECTOR;
            let in_sector = package_offset % SECTOR;
            let count = (bytes.len() - done).min(SECTOR - in_sector);
            let target_sector = usize::from(pending.start_sector)
                .checked_add(relative_sector)
                .ok_or(StoreError::NoSpace)?;
            if target_sector >= usize::from(BANK_DATA_SECTORS) {
                return Err(StoreError::NoSpace);
            }
            let lba = Self::data_lba(pending.next_catalogue.bank, target_sector as u16);
            let mut block = [0; SECTOR];
            self.device.read_sector(lba, &mut block).map_err(StoreError::Io)?;
            block[in_sector..in_sector + count].copy_from_slice(&bytes[done..done + count]);
            self.write_block(lba, &block)?;
            done += count;
        }
        pending.written = end;
        self.pending = Some(pending);
        Ok(())
    }

    fn load_pending_package(&mut self, pending: PendingInstall) -> Result<(), StoreError> {
        let length = pending.total_len as usize;
        let mut remaining = length;
        let mut copied = 0usize;
        for sector in 0..pending.sectors {
            let relative = pending.start_sector.checked_add(sector).ok_or(StoreError::Corrupt)?;
            let mut block = [0; SECTOR];
            self.device.read_sector(Self::data_lba(pending.next_catalogue.bank, relative), &mut block)
                .map_err(StoreError::Io)?;
            let used = remaining.min(SECTOR);
            self.scratch[copied..copied + used].copy_from_slice(&block[..used]);
            copied += used;
            remaining -= used;
        }
        if remaining != 0 {
            return Err(StoreError::Corrupt);
        }
        Ok(())
    }

    pub fn commit_install<P: PackageInstallPolicy>(
        &mut self,
        caller: TaskIdentity,
        token: InstallToken,
        verifier: &TrustStore<'_>,
        policy: &P,
    ) -> Result<u64, StoreError> {
        self.authorize(caller)?;
        let pending = self.pending.ok_or(StoreError::BadToken)?;
        if pending.token != token {
            return Err(StoreError::BadToken);
        }
        if pending.written != pending.total_len {
            return Err(StoreError::Incomplete);
        }
        self.load_pending_package(pending)?;
        let length = pending.total_len as usize;
        let (version, package_hash) = {
            let package = PackageView::parse(&self.scratch[..length]).map_err(StoreError::InvalidPackage)?;
            if package.app_id != pending.app_id.as_str() {
                return Err(StoreError::AppIdMismatch);
            }
            verifier.verify(&package).map_err(StoreError::Signature)?;
            Image::parse(package.elf).map_err(|_| StoreError::InvalidElf)?;
            policy.authorize(&package)?;
            (package.app_version, sha256(&self.scratch[..length]))
        };

        let mut next = pending.next_catalogue;
        if next.count >= MAX_INSTALLED {
            return Err(StoreError::TooManyPackages);
        }
        next.entries[next.count] = InstalledPackage {
            app_id: pending.app_id,
            version,
            length: pending.total_len,
            start_sector: pending.start_sector,
            sectors: pending.sectors,
            sha256: package_hash,
        };
        next.count += 1;
        self.flush()?;
        let manifest = encode_catalogue(&next);
        self.write_block(Self::bank_base(next.bank), &manifest)?;
        self.flush()?;
        self.pending = None;
        Ok(next.generation)
    }

    pub fn abort_install(&mut self, caller: TaskIdentity, token: InstallToken) -> Result<(), StoreError> {
        self.authorize(caller)?;
        let pending = self.pending.ok_or(StoreError::BadToken)?;
        if pending.token != token {
            return Err(StoreError::BadToken);
        }
        self.pending = None;
        Ok(())
    }

    pub fn uninstall(&mut self, caller: TaskIdentity, app_id: AppId) -> Result<u64, StoreError> {
        self.authorize(caller)?;
        if self.pending.is_some() {
            return Err(StoreError::Busy);
        }
        let old = self.load_catalogue()?;
        if old.find(app_id).is_none() {
            return Err(StoreError::NotFound);
        }
        let target_bank = 1 - old.bank;
        let next = self.copy_forward(old, target_bank, Some(app_id))?;
        self.flush()?;
        let manifest = encode_catalogue(&next);
        self.write_block(Self::bank_base(next.bank), &manifest)?;
        self.flush()?;
        Ok(next.generation)
    }

    pub fn list_installed(&mut self, caller: TaskIdentity) -> Result<InstalledPackages, StoreError> {
        self.authorize(caller)?;
        let catalogue = self.load_catalogue()?;
        Ok(InstalledPackages {
            generation: catalogue.generation,
            entries: catalogue.entries,
            count: catalogue.count,
        })
    }

    pub fn open_installed(&mut self, caller: TaskIdentity, app_id: AppId) -> Result<PackageView<'_>, StoreError> {
        self.authorize(caller)?;
        let catalogue = self.load_catalogue()?;
        let index = catalogue.find(app_id).ok_or(StoreError::NotFound)?;
        let entry = catalogue.entries[index];
        self.read_entry(catalogue.bank, &entry)?;
        PackageView::parse(&self.scratch[..entry.length as usize]).map_err(StoreError::InvalidPackage)
    }
}

fn decode_catalogue(bytes: &[u8; SECTOR], bank: usize) -> Result<Catalogue, StoreError> {
    if &bytes[..8] != MANIFEST_MAGIC || !catalogue_crc_valid(bytes) {
        return Err(StoreError::Corrupt);
    }
    let generation = u64::from_le_bytes(bytes[8..16].try_into().map_err(|_| StoreError::Corrupt)?);
    let count = usize::from(bytes[16]);
    let stored_bank = usize::from(bytes[17]);
    let capacity = u16::from_le_bytes(bytes[18..20].try_into().map_err(|_| StoreError::Corrupt)?);
    if generation == 0
        || count > MAX_INSTALLED
        || stored_bank != bank
        || capacity != BANK_DATA_SECTORS
        || bytes[20..MANIFEST_HEADER].iter().any(|byte| *byte != 0)
    {
        return Err(StoreError::Corrupt);
    }
    let mut catalogue = Catalogue {
        generation,
        bank,
        entries: [EMPTY_PACKAGE; MAX_INSTALLED],
        count,
    };
    let mut next_sector = 0u16;
    for index in 0..count {
        let start = MANIFEST_HEADER + index * ENTRY_SIZE;
        let entry = bytes.get(start..start + ENTRY_SIZE).ok_or(StoreError::Corrupt)?;
        let id_bytes: &[u8; 32] = entry[1..33].try_into().map_err(|_| StoreError::Corrupt)?;
        let app_id = AppId::decode(entry[0], id_bytes)?;
        let version = [
            u16::from_le_bytes(entry[33..35].try_into().map_err(|_| StoreError::Corrupt)?),
            u16::from_le_bytes(entry[35..37].try_into().map_err(|_| StoreError::Corrupt)?),
            u16::from_le_bytes(entry[37..39].try_into().map_err(|_| StoreError::Corrupt)?),
        ];
        let length = u32::from_le_bytes(entry[39..43].try_into().map_err(|_| StoreError::Corrupt)?);
        let start_sector = u16::from_le_bytes(entry[43..45].try_into().map_err(|_| StoreError::Corrupt)?);
        let sectors = u16::from_le_bytes(entry[45..47].try_into().map_err(|_| StoreError::Corrupt)?);
        let digest: [u8; 32] = entry[47..79].try_into().map_err(|_| StoreError::Corrupt)?;
        let expected_sectors = length.div_ceil(SECTOR as u32) as u16;
        if length == 0
            || length as usize > MAX_PACKAGE_BYTES
            || sectors != expected_sectors
            || start_sector != next_sector
            || start_sector.checked_add(sectors).is_none_or(|end| end > BANK_DATA_SECTORS)
            || entry[79] != 0
            || catalogue.entries[..index].iter().any(|previous| previous.app_id == app_id)
        {
            return Err(StoreError::Corrupt);
        }
        next_sector = next_sector.checked_add(sectors).ok_or(StoreError::Corrupt)?;
        catalogue.entries[index] = InstalledPackage {
            app_id,
            version,
            length,
            start_sector,
            sectors,
            sha256: digest,
        };
    }
    let end = MANIFEST_HEADER + count * ENTRY_SIZE;
    if bytes[end..MANIFEST_CRC].iter().any(|byte| *byte != 0) {
        return Err(StoreError::Corrupt);
    }
    Ok(catalogue)
}

fn catalogue_crc_valid(bytes: &[u8; SECTOR]) -> bool {
    let stored = u32::from_le_bytes([
        bytes[MANIFEST_CRC],
        bytes[MANIFEST_CRC + 1],
        bytes[MANIFEST_CRC + 2],
        bytes[MANIFEST_CRC + 3],
    ]);
    crate::boot_bundle::crc32(&bytes[..MANIFEST_CRC]) == stored
}

fn encode_catalogue(catalogue: &Catalogue) -> [u8; SECTOR] {
    let mut bytes = [0; SECTOR];
    bytes[..8].copy_from_slice(MANIFEST_MAGIC);
    bytes[8..16].copy_from_slice(&catalogue.generation.to_le_bytes());
    bytes[16] = catalogue.count as u8;
    bytes[17] = catalogue.bank as u8;
    bytes[18..20].copy_from_slice(&BANK_DATA_SECTORS.to_le_bytes());
    for (index, package) in catalogue.entries[..catalogue.count].iter().enumerate() {
        let start = MANIFEST_HEADER + index * ENTRY_SIZE;
        let entry = &mut bytes[start..start + ENTRY_SIZE];
        entry[0] = package.app_id.len;
        entry[1..33].copy_from_slice(&package.app_id.bytes);
        entry[33..35].copy_from_slice(&package.version[0].to_le_bytes());
        entry[35..37].copy_from_slice(&package.version[1].to_le_bytes());
        entry[37..39].copy_from_slice(&package.version[2].to_le_bytes());
        entry[39..43].copy_from_slice(&package.length.to_le_bytes());
        entry[43..45].copy_from_slice(&package.start_sector.to_le_bytes());
        entry[45..47].copy_from_slice(&package.sectors.to_le_bytes());
        entry[47..79].copy_from_slice(&package.sha256);
    }
    let crc = crate::boot_bundle::crc32(&bytes[..MANIFEST_CRC]);
    bytes[MANIFEST_CRC..].copy_from_slice(&crc.to_le_bytes());
    bytes
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(bytes);
    let mut result = [0; 32];
    result.copy_from_slice(&digest);
    result
}
