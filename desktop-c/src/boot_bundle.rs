//! Fixed-order read-only boot bundle: three boot ELFs and a package catalog.
//! CRC detects accidental corruption, not malicious substitution.
pub const MAX_FILE: usize = 1024 * 1024;
const HEADER: usize = 40;
#[derive(Debug, PartialEq, Eq)]
pub enum Error { Header, Bounds, Checksum }

pub fn unpack(file: &[u8]) -> Result<[&[u8]; 4], Error> {
    if file.len() < HEADER || file.get(..8) != Some(b"AIOSRB02") { return Err(Error::Header); }
    if file.len() > MAX_FILE { return Err(Error::Bounds); }
    let mut parts: [&[u8];4] = [&[];4];
    let mut start=HEADER;
    for (i, part) in parts.iter_mut().enumerate() {
        let pos=8+i*8;
        let len=u32::from_le_bytes(file[pos..pos+4].try_into().unwrap()) as usize;
        let crc=u32::from_le_bytes(file[pos+4..pos+8].try_into().unwrap());
        if len==0 { return Err(Error::Bounds); }
        let end=start.checked_add(len).ok_or(Error::Bounds)?;
        *part=file.get(start..end).ok_or(Error::Bounds)?;
        if crc32(part)!=crc { return Err(Error::Checksum); }
        start=end;
    }
    if start!=file.len() { return Err(Error::Bounds); }
    Ok(parts)
}
pub(crate) fn crc32(bytes:&[u8])->u32{
    let mut n=u32::MAX;
    for &b in bytes {
        n^=u32::from(b);
        for _ in 0..8 { n=(n>>1)^(0xedb88320 & 0u32.wrapping_sub(n&1)); }
    }
    !n
}
