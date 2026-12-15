//! Two-sector, single-writer recovery record. Use only on an explicitly
//! allocated region. This is not a filesystem or a proof of hardware durability.
use crate::block::{BlockWrite, Error as DeviceError, SECTOR};

const MAGIC: [u8; 8] = *b"AIOSJR01";
const HEADER: usize = 16;
const CRC_OFFSET: usize = SECTOR - 4;
pub const PAYLOAD: usize = CRC_OFFSET - HEADER;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Io(DeviceError),
    Uncertain(DeviceError),
    Corrupt,
    SequenceExhausted,
    NeedsReset,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Record {
    pub sequence: u64,
    pub payload: [u8; PAYLOAD],
}

/// A guard over two consecutive LBAs. A handle that encounters a write or
/// flush error is fenced. Before opening another handle after either error,
/// reset/reinitialize the backend so recovery cannot read stale dirty cache.
pub struct Journal<'a, D> {
    device: &'a mut D,
    start: u64,
    fenced: bool,
}

impl<'a, D: BlockWrite> Journal<'a, D> {
    pub fn new(device: &'a mut D, start: u64) -> Result<Self, Error> {
        if start.checked_add(2).is_none_or(|end| end > device.sectors()) {
            return Err(Error::Io(DeviceError::Bounds));
        }
        Ok(Self { device, start, fenced: false })
    }

    pub(crate) fn needs_reset(&self) -> bool { self.fenced }

    pub fn recover(&mut self) -> Result<Option<Record>, Error> {
        if self.fenced { return Err(Error::NeedsReset); }
        let mut slots = [[0; SECTOR]; 2];
        for (i, slot) in slots.iter_mut().enumerate() {
            self.device.read_sector(self.start + i as u64, slot).map_err(Error::Io)?;
        }
        match (decode(&slots[0], 0), decode(&slots[1], 1)) {
            (Some(a), Some(b)) => {
                if a.sequence.abs_diff(b.sequence) != 1 {
                    return Err(Error::Corrupt);
                }
                Ok(Some(if a.sequence > b.sequence { a } else { b }))
            }
            (Some(a), None) | (None, Some(a)) => Ok(Some(a)),
            (None, None) if slots.iter().flatten().all(|b| *b == 0) => Ok(None),
            (None, None) => Err(Error::Corrupt),
        }
    }

    pub fn commit(&mut self, payload: &[u8; PAYLOAD]) -> Result<u64, Error> {
        let previous = self.recover()?;
        let sequence = match previous {
            Some(previous) => previous.sequence.checked_add(1).ok_or(Error::SequenceExhausted)?,
            None => 1,
        };
        let target = self.start + (sequence - 1) % 2;
        let mut bytes = [0; SECTOR];
        bytes[..8].copy_from_slice(&MAGIC);
        bytes[8..HEADER].copy_from_slice(&sequence.to_le_bytes());
        bytes[HEADER..CRC_OFFSET].copy_from_slice(payload);
        let checksum = crate::boot_bundle::crc32(&bytes[..CRC_OFFSET]);
        bytes[CRC_OFFSET..].copy_from_slice(&checksum.to_le_bytes());
        if let Err(error) = self.device.write_sector(target, &bytes) {
            self.fenced = true;
            return Err(Error::Io(error));
        }
        if let Err(error) = self.device.flush() {
            self.fenced = true;
            return Err(Error::Uncertain(error));
        }
        Ok(sequence)
    }
}

fn decode(bytes: &[u8; SECTOR], slot: u64) -> Option<Record> {
    if bytes[..8] != MAGIC { return None; }
    let sequence = u64::from_le_bytes(bytes[8..HEADER].try_into().ok()?);
    if sequence.checked_sub(1)? % 2 != slot { return None; }
    let expected = u32::from_le_bytes(bytes[CRC_OFFSET..].try_into().ok()?);
    if crate::boot_bundle::crc32(&bytes[..CRC_OFFSET]) != expected { return None; }
    Some(Record { sequence, payload: bytes[HEADER..CRC_OFFSET].try_into().ok()? })
}
