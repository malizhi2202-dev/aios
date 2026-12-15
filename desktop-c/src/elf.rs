//! AIOS fixed-address ELF64 subset. Validation is allocation-free and the
//! finished image borrows immutable input; no mappings are made while parsing.
const PAGE: u64 = 4096;
pub const START: u64 = 0x80_0000_0000;
pub const STACK: u64 = START + 511 * PAGE;
const GUARD: u64 = STACK - PAGE;
const MAX_HEADERS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Header, Table, Unsupported, Bounds, Align, Flags, Overlap, Entry,
}

#[derive(Debug, Clone, Copy)]
pub struct Segment<'a> {
    pub addr: u64,
    pub end: u64,
    pub file: &'a [u8],
    pub writable: bool,
    pub executable: bool,
}
impl Segment<'_> {
    pub fn start_page(self) -> u64 { self.addr & !(PAGE - 1) }
    pub fn end_page(self) -> u64 { (self.end + PAGE - 1) & !(PAGE - 1) }
}

#[derive(Debug)]
pub struct Image<'a> {
    entry: u64,
    segments: [Option<Segment<'a>>; MAX_HEADERS],
}
impl<'a> Image<'a> {
    pub fn entry(&self) -> u64 { self.entry }
    pub fn segments(&self) -> impl Iterator<Item = Segment<'a>> + '_ {
        self.segments.iter().flatten().copied()
    }

    pub fn parse(b: &'a [u8]) -> Result<Self, Error> {
        let h = b.get(..64).ok_or(Error::Header)?;
        if h[..7] != *b"\x7fELF\x02\x01\x01"
            || h[7..9] != [0, 0] || u16_at(h,16) != 2 || u16_at(h,18) != 62
            || u32_at(h,20) != 1 || u32_at(h,48) != 0 || u16_at(h,52) != 64 {
            return Err(Error::Header);
        }
        let ph = usize::try_from(u64_at(h,32)).map_err(|_| Error::Table)?;
        let count = usize::from(u16_at(h,56));
        if ph < 64 || u16_at(h,54) != 56 || !(1..=MAX_HEADERS).contains(&count) {
            return Err(Error::Table);
        }
        let header_end = ph.checked_add(count * 56).ok_or(Error::Table)?;
        let table = b.get(ph..header_end).ok_or(Error::Table)?;
        let mut elf = Self { entry: u64_at(h,24), segments: [None; MAX_HEADERS] };
        let mut entry_good = false;
        for (i, p) in table.chunks_exact(56).enumerate() {
            match u32_at(p,0) {
                0 => continue,
                1 => {},
                _ => return Err(Error::Unsupported),
            }
            let flags = u32_at(p,4);
            if !matches!(flags, 4 | 5 | 6) { return Err(Error::Flags); }
            let offset = u64_at(p,8);
            let addr = u64_at(p,16);
            let filesz = u64_at(p,32);
            let memsz = u64_at(p,40);
            let align = u64_at(p,48);
            let end = addr.checked_add(memsz).ok_or(Error::Bounds)?;
            let file_end = offset.checked_add(filesz).ok_or(Error::Bounds)?;
            if filesz > memsz || memsz == 0 || addr < START || end > GUARD {
                return Err(Error::Bounds);
            }
            let first = usize::try_from(offset).map_err(|_| Error::Bounds)?;
            let last = usize::try_from(file_end).map_err(|_| Error::Bounds)?;
            let file = b.get(first..last).ok_or(Error::Bounds)?;
            if addr % PAGE != offset % PAGE || (align > 1 &&
                (!align.is_power_of_two() || addr % align != offset % align)) {
                return Err(Error::Align);
            }
            let seg = Segment { addr, end, file, writable: flags & 2 != 0, executable: flags & 1 != 0 };
            if elf.segments().any(|prior| prior.end_page() > seg.start_page()) {
                return Err(Error::Overlap);
            }
            // AIOS requires the entry to point to initialized executable bytes, not zero-fill.
            entry_good |= seg.executable && (addr..addr + filesz).contains(&elf.entry);
            elf.segments[i] = Some(seg);
        }
        if !entry_good { return Err(Error::Entry); }
        Ok(elf)
    }
}
fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes(b[i..i+2].try_into().unwrap())
}
fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i+4].try_into().unwrap())
}
fn u64_at(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i+8].try_into().unwrap())
}
