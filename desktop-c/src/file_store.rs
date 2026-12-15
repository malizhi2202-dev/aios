//! Bounded named files in disjoint per-workspace regions on an explicit block device.
//! The scheduler supplies the caller identity; it must never be taken from user bytes.
use crate::block::{BlockWrite, DeviceFence, Error as Io, SECTOR};

pub const MAX_FILES: usize = 8;
pub const MAX_PATH: usize = 32;
pub const MAX_READ: usize = SECTOR;
const MAGIC: &[u8; 8] = b"AIOSFS04";
const ENTRY_SIZE: usize = 48;
const ENTRIES_START: usize = 24;
const CRC_OFFSET: usize = SECTOR - 4;

#[derive(Clone, Copy)]
pub struct Region { pub owner: u64, pub first: u64, pub sectors: u64 }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Layout, Denied, Conflict, InvalidPath, InvalidLength, NotFound, TooManyFiles,
    NoSpace, BufferTooSmall, Corrupt, SequenceExhausted, NeedsReset,
    Io(Io), Uncertain(Io),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PathEntry { len: u8, bytes: [u8; MAX_PATH] }
impl Default for PathEntry {
    fn default() -> Self { Self { len: 0, bytes: [0; MAX_PATH] } }
}
impl PathEntry {
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len as usize]).expect("validated on write or recovery")
    }
    fn parse(path: &str) -> Result<Self, Error> {
        if path.len() < 2 || path.len() > MAX_PATH || !path.starts_with('/') || path.ends_with('/')
            || path.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7f || b == b'\\')
            || path.split('/').skip(1).any(|s| s.is_empty() || s == "." || s == "..") {
            return Err(Error::InvalidPath);
        }
        let mut entry = Self::default();
        entry.len = path.len() as u8;
        entry.bytes[..path.len()].copy_from_slice(path.as_bytes());
        Ok(entry)
    }
    fn decode(len: u8, bytes: &[u8; MAX_PATH]) -> Result<Self, Error> {
        let len = len as usize;
        let path = core::str::from_utf8(&bytes[..len.min(MAX_PATH)]).map_err(|_| Error::Corrupt)?;
        let parsed = Self::parse(path).map_err(|_| Error::Corrupt)?;
        if len > MAX_PATH || parsed.len as usize != len || bytes[len..].iter().any(|b| *b != 0) {
            return Err(Error::Corrupt);
        }
        Ok(parsed)
    }
}

#[derive(Clone, Copy)]
struct File {
    path: PathEntry,
    len: u32,
    start: u16,
    sectors: u16,
    crc: u32,
}
impl File {
    const EMPTY: Self = Self { path: PathEntry { len: 0, bytes: [0; MAX_PATH] },
        len: 0, start: 0, sectors: 0, crc: 0 };
}
#[derive(Clone, Copy)]
struct Manifest { generation: u64, count: usize, files: [File; MAX_FILES], bank: usize }
impl Manifest {
    const EMPTY: Self = Self { generation: 0, count: 0, files: [File::EMPTY; MAX_FILES], bank: 1 };
    fn find(&self, path: PathEntry) -> Option<usize> {
        self.files[..self.count].iter().position(|f| f.path == path)
    }
}

pub struct FileStore<'a, D> {
    device: &'a mut D,
    regions: &'a [Region],
    needs_reset: bool,
    shared_fence: Option<&'a mut DeviceFence>,
}
impl<'a, D: BlockWrite> FileStore<'a, D> {
    fn validate_layout(device: &D, regions: &[Region]) -> Result<(), Error> {
        if regions.is_empty() { return Err(Error::Layout); }
        for (i, region) in regions.iter().enumerate() {
            let end = region.first.checked_add(region.sectors).ok_or(Error::Layout)?;
            let half = region.sectors / 2;
            if region.owner == 0 || region.sectors < 4 || region.sectors % 2 != 0
                || half - 1 > u16::MAX as u64 || end > device.sectors()
                || regions[..i].iter().any(|other| {
                    let other_end = other.first.saturating_add(other.sectors);
                    other.owner == region.owner || (region.first < other_end && other.first < end)
                }) {
                return Err(Error::Layout);
            }
        }
        Ok(())
    }

    pub fn new(device: &'a mut D, regions: &'a [Region]) -> Result<Self, Error> {
        Self::validate_layout(device, regions)?;
        Ok(Self { device, regions, needs_reset: false, shared_fence: None })
    }

    pub fn new_with_fence(
        device: &'a mut D,
        regions: &'a [Region],
        shared_fence: &'a mut DeviceFence,
    ) -> Result<Self, Error> {
        Self::validate_layout(device, regions)?;
        Ok(Self { device, regions, needs_reset: false, shared_fence: Some(shared_fence) })
    }

    fn authorize(&self, caller: u64, requested: u64) -> Result<Region, Error> {
        if caller == 0 || caller != requested { return Err(Error::Denied); }
        let region = self.regions.iter().find(|r| r.owner == caller)
            .copied().ok_or(Error::Denied)?;
        if self.needs_reset || self.shared_fence.as_ref().is_some_and(|fence| fence.needs_reset()) {
            return Err(Error::NeedsReset);
        }
        Ok(region)
    }
    fn base(region: Region, bank: usize) -> u64 { region.first + bank as u64 * (region.sectors / 2) }
    fn capacity(region: Region) -> u16 { (region.sectors / 2 - 1) as u16 }

    fn decode_manifest(bytes: &[u8; SECTOR], region: Region, bank: usize) -> Result<Manifest, Error> {
        if &bytes[..8] != MAGIC || crate::boot_bundle::crc32(&bytes[..CRC_OFFSET])
            != u32::from_le_bytes(bytes[CRC_OFFSET..].try_into().unwrap()) {
            return Err(Error::Corrupt);
        }
        let generation = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let count = bytes[16] as usize;
        let capacity = u16::from_le_bytes(bytes[17..19].try_into().unwrap());
        if generation == 0 || count > MAX_FILES || capacity != Self::capacity(region)
            || bytes[19..ENTRIES_START].iter().any(|b| *b != 0) {
            return Err(Error::Corrupt);
        }
        let mut manifest = Manifest { generation, count, files: [File::EMPTY; MAX_FILES], bank };
        let mut next = 0u16;
        for i in 0..count {
            let e = &bytes[ENTRIES_START + i*ENTRY_SIZE..ENTRIES_START + (i+1)*ENTRY_SIZE];
            let path_bytes: &[u8; MAX_PATH] = (&e[1..33]).try_into().unwrap();
            let path = PathEntry::decode(e[0], path_bytes)?;
            let len = u32::from_le_bytes(e[33..37].try_into().unwrap());
            let start = u16::from_le_bytes(e[37..39].try_into().unwrap());
            let sectors = u16::from_le_bytes(e[39..41].try_into().unwrap());
            let crc = u32::from_le_bytes(e[41..45].try_into().unwrap());
            let expected = len.div_ceil(SECTOR as u32) as u16;
            if start != next || sectors != expected || start.checked_add(sectors).is_none_or(|x| x > capacity)
                || e[45..].iter().any(|b| *b != 0) || manifest.find(path).is_some() {
                return Err(Error::Corrupt);
            }
            next += sectors;
            manifest.files[i] = File { path, len, start, sectors, crc };
        }
        if bytes[ENTRIES_START + count*ENTRY_SIZE..CRC_OFFSET].iter().any(|b| *b != 0) {
            return Err(Error::Corrupt);
        }
        Ok(manifest)
    }

    fn encode_manifest(manifest: &Manifest, region: Region) -> [u8; SECTOR] {
        let mut bytes = [0; SECTOR];
        bytes[..8].copy_from_slice(MAGIC);
        bytes[8..16].copy_from_slice(&manifest.generation.to_le_bytes());
        bytes[16] = manifest.count as u8;
        bytes[17..19].copy_from_slice(&Self::capacity(region).to_le_bytes());
        for (i, f) in manifest.files[..manifest.count].iter().enumerate() {
            let e = &mut bytes[ENTRIES_START + i*ENTRY_SIZE..ENTRIES_START + (i+1)*ENTRY_SIZE];
            e[0] = f.path.len;
            e[1..33].copy_from_slice(&f.path.bytes);
            e[33..37].copy_from_slice(&f.len.to_le_bytes());
            e[37..39].copy_from_slice(&f.start.to_le_bytes());
            e[39..41].copy_from_slice(&f.sectors.to_le_bytes());
            e[41..45].copy_from_slice(&f.crc.to_le_bytes());
        }
        let crc = crate::boot_bundle::crc32(&bytes[..CRC_OFFSET]);
        bytes[CRC_OFFSET..].copy_from_slice(&crc.to_le_bytes());
        bytes
    }

    fn load(&mut self, region: Region) -> Result<Manifest, Error> {
        let mut block = [0; SECTOR];
        let mut chosen = Manifest::EMPTY;
        let mut any_nonblank = false;
        let mut valid = false;
        for bank in 0..2 {
            self.device.read_sector(Self::base(region, bank), &mut block).map_err(Error::Io)?;
            any_nonblank |= block.iter().any(|b| *b != 0);
            if let Ok(candidate) = Self::decode_manifest(&block, region, bank) {
                if !valid || candidate.generation > chosen.generation {
                    chosen = candidate;
                }
                valid = true;
            }
        }
        if !valid && any_nonblank { return Err(Error::Corrupt); }
        if valid {
            for file in &chosen.files[..chosen.count] {
                let mut crc = u32::MAX;
                let mut remaining = file.len as usize;
                for sector in 0..file.sectors as u64 {
                    self.device.read_sector(Self::base(region, chosen.bank)+1+file.start as u64+sector, &mut block)
                        .map_err(Error::Io)?;
                    let used = remaining.min(SECTOR);
                    crc = crc_update(crc, &block[..used]);
                    remaining -= used;
                }
                if remaining != 0 || !crc != file.crc { return Err(Error::Corrupt); }
            }
        }
        Ok(chosen)
    }

    pub fn read(&mut self, caller: u64, requested: u64, path: &str, offset: u32,
                out: &mut [u8]) -> Result<usize, Error> {
        let region = self.authorize(caller, requested)?;
        let path = PathEntry::parse(path)?;
        if out.len() > MAX_READ { return Err(Error::InvalidLength); }
        let manifest = self.load(region)?;
        let file = manifest.find(path).map(|i| manifest.files[i]).ok_or(Error::NotFound)?;
        if offset > file.len { return Err(Error::InvalidLength); }
        let size = (file.len - offset) as usize;
        if size > out.len() && out.len() < MAX_READ { return Err(Error::BufferTooSmall); }
        let take = size.min(out.len());
        let mut scratch = [0; MAX_READ];
        let mut done = 0usize;
        while done < take {
            let absolute = offset as usize + done;
            let sector = absolute / SECTOR;
            let position = absolute % SECTOR;
            let mut block = [0; SECTOR];
            self.device.read_sector(Self::base(region, manifest.bank)+1+file.start as u64+sector as u64, &mut block)
                .map_err(Error::Io)?;
            let n = (take-done).min(SECTOR-position);
            scratch[done..done+n].copy_from_slice(&block[position..position+n]);
            done += n;
        }
        out[..take].copy_from_slice(&scratch[..take]);
        Ok(take)
    }

    pub fn list(&mut self, caller: u64, requested: u64, out: &mut [PathEntry]) -> Result<usize, Error> {
        let region = self.authorize(caller, requested)?;
        let manifest = self.load(region)?;
        if out.len() < manifest.count { return Err(Error::BufferTooSmall); }
        for (dst, file) in out.iter_mut().zip(manifest.files[..manifest.count].iter()) { *dst = file.path; }
        Ok(manifest.count)
    }

    pub fn file_size(&mut self, caller: u64, requested: u64, path: &str) -> Result<Option<u32>, Error> {
        let region = self.authorize(caller, requested)?;
        let path = PathEntry::parse(path)?;
        let manifest = self.load(region)?;
        Ok(manifest.find(path).map(|index| manifest.files[index].len))
    }

    pub fn total_bytes(&mut self, caller: u64, requested: u64) -> Result<u64, Error> {
        let region = self.authorize(caller, requested)?;
        let manifest = self.load(region)?;
        manifest.files[..manifest.count].iter().try_fold(0u64, |sum, file| {
            sum.checked_add(u64::from(file.len)).ok_or(Error::Corrupt)
        })
    }

    /// Return the workspace-wide manifest generation; an empty workspace is 0.
    pub fn generation(&mut self, caller: u64, requested: u64) -> Result<u64, Error> {
        let region = self.authorize(caller, requested)?;
        Ok(self.load(region)?.generation)
    }

    /// Compute the resulting content-byte usage for a write without modifying
    /// the on-disk manifest. Replacing a path counts only its new length.
    pub fn projected_bytes(
        &mut self,
        caller: u64,
        requested: u64,
        path: &str,
        new_length: u64,
    ) -> Result<u64, Error> {
        let region = self.authorize(caller, requested)?;
        let path = PathEntry::parse(path)?;
        if new_length > u32::MAX as u64 { return Err(Error::NoSpace); }
        let manifest = self.load(region)?;
        let total = manifest.files[..manifest.count].iter().try_fold(0u64, |sum, file| {
            sum.checked_add(u64::from(file.len)).ok_or(Error::Corrupt)
        })?;
        let replaced = manifest.find(path)
            .map(|index| u64::from(manifest.files[index].len)).unwrap_or(0);
        total.checked_sub(replaced).and_then(|remaining| remaining.checked_add(new_length))
            .ok_or(Error::Corrupt)
    }

    fn write_block(&mut self, lba: u64, bytes: &[u8; SECTOR]) -> Result<(), Error> {
        self.device.write_sector(lba, bytes).map_err(|e| { self.mark_needs_reset(); Error::Io(e) })
    }
    fn flush(&mut self) -> Result<(), Error> {
        self.device.flush().map_err(|e| { self.mark_needs_reset(); Error::Uncertain(e) })
    }
    fn mark_needs_reset(&mut self) {
        self.needs_reset = true;
        if let Some(fence) = self.shared_fence.as_mut() { fence.mark_needs_reset(); }
    }
    fn commit(&mut self, region: Region, old: Manifest, change: Change<'_>) -> Result<u64, Error> {
        let mut next = Manifest { generation: old.generation.checked_add(1).ok_or(Error::SequenceExhausted)?,
            count: 0, files: [File::EMPTY; MAX_FILES], bank: 1-old.bank };
        let mut next_sector = 0u16;
        let replacing = match change { Change::Write(path,_) | Change::Delete(path) => old.find(path) };
        let new_count = old.count + usize::from(matches!(change, Change::Write(..)) && replacing.is_none())
            - usize::from(matches!(change, Change::Delete(..)) && replacing.is_some());
        if new_count > MAX_FILES { return Err(Error::TooManyFiles); }
        if matches!(change, Change::Delete(..)) && replacing.is_none() { return Err(Error::NotFound); }
        // Preflight capacity before touching the inactive bank.
        let mut required = 0u64;
        for (i, f) in old.files[..old.count].iter().enumerate() {
            if Some(i) != replacing { required += f.sectors as u64; }
        }
        if let Change::Write(_, bytes) = change { required += bytes.len().div_ceil(SECTOR) as u64; }
        if required > Self::capacity(region) as u64 || required > u16::MAX as u64 { return Err(Error::NoSpace); }
        let target_base = Self::base(region, next.bank)+1;
        let old_base = Self::base(region, old.bank)+1;
        let mut block = [0; SECTOR];
        for (i, file) in old.files[..old.count].iter().enumerate() {
            if Some(i) == replacing { continue; }
            for j in 0..file.sectors as u64 {
                self.device.read_sector(old_base+file.start as u64+j, &mut block).map_err(Error::Io)?;
                self.write_block(target_base+next_sector as u64+j, &block)?;
            }
            let mut copied = *file;
            copied.start = next_sector;
            next.files[next.count] = copied;
            next.count += 1;
            next_sector += file.sectors;
        }
        if let Change::Write(path, bytes) = change {
            let mut crc = u32::MAX;
            let count = bytes.len().div_ceil(SECTOR);
            for (i, chunk) in bytes.chunks(SECTOR).enumerate() {
                block = [0; SECTOR];
                block[..chunk.len()].copy_from_slice(chunk);
                crc = crc_update(crc, chunk);
                self.write_block(target_base+next_sector as u64+i as u64, &block)?;
            }
            next.files[next.count] = File { path, len: bytes.len() as u32, start: next_sector,
                sectors: count as u16, crc: !crc };
            next.count += 1;
        }
        self.flush()?;
        let manifest = Self::encode_manifest(&next, region);
        self.write_block(Self::base(region, next.bank), &manifest)?;
        self.flush()?;
        Ok(next.generation)
    }
    /// Create without replacement in the same verified manifest snapshot.
    pub fn create(&mut self, caller:u64, requested:u64, path:&str, bytes:&[u8])->Result<u64,Error>{
        let region=self.authorize(caller,requested)?;
        let path=PathEntry::parse(path)?;
        if bytes.len()>u32::MAX as usize{return Err(Error::NoSpace);}
        let old=self.load(region)?;
        if old.find(path).is_some(){return Err(Error::Conflict);}
        self.commit(region,old,Change::Write(path,bytes))
    }

    pub fn write(&mut self, caller: u64, requested: u64, path: &str, bytes: &[u8]) -> Result<u64, Error> {
        let region = self.authorize(caller, requested)?;
        let path = PathEntry::parse(path)?;
        if bytes.len() > u32::MAX as usize { return Err(Error::NoSpace); }
        let old = self.load(region)?;
        self.commit(region, old, Change::Write(path, bytes))
    }

    /// Write only if the entire workspace manifest still has the reviewed
    /// generation. The comparison is complete before `commit` can write a
    /// sector, including when an unrelated file changed.
    pub fn write_if_generation(
        &mut self,
        caller: u64,
        requested: u64,
        path: &str,
        bytes: &[u8],
        expected_generation: u64,
    ) -> Result<u64, Error> {
        let region = self.authorize(caller, requested)?;
        let path = PathEntry::parse(path)?;
        if bytes.len() > u32::MAX as usize { return Err(Error::NoSpace); }
        let old = self.load(region)?;
        if old.generation != expected_generation { return Err(Error::Conflict); }
        self.commit(region, old, Change::Write(path, bytes))
    }

    pub fn delete(&mut self, caller: u64, requested: u64, path: &str) -> Result<u64, Error> {
        let region = self.authorize(caller, requested)?;
        let path = PathEntry::parse(path)?;
        let old = self.load(region)?;
        self.commit(region, old, Change::Delete(path))
    }

    pub fn delete_if_generation(
        &mut self,
        caller: u64,
        requested: u64,
        path: &str,
        expected_generation: u64,
    ) -> Result<u64, Error> {
        let region = self.authorize(caller, requested)?;
        let path = PathEntry::parse(path)?;
        let old = self.load(region)?;
        if old.generation != expected_generation { return Err(Error::Conflict); }
        self.commit(region, old, Change::Delete(path))
    }
}

#[derive(Clone, Copy)]
enum Change<'a> { Write(PathEntry, &'a [u8]), Delete(PathEntry) }
fn crc_update(mut crc: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 { crc = (crc >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(crc & 1)); }
    }
    crc
}
