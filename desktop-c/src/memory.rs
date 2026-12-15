pub const PAGE: u64 = 4096;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    Unaligned,
    Overflow,
    Overlap,
    Full,
}

#[derive(Clone, Copy)]
struct Region {
    start: u64,
    next: u64,
    end: u64,
}

/// Bootstrap monotonic physical-frame allocator. Consumed ranges remain
/// reserved and cannot be accidentally registered again. No free operation.
pub struct Frames<const N: usize> {
    regions: [Region; N],
    len: usize,
}

impl<const N: usize> Default for Frames<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> Frames<N> {
    pub const fn new() -> Self {
        Self { regions: [Region { start: 0, next: 0, end: 0 }; N], len: 0 }
    }

    pub fn add(&mut self, mut start: u64, pages: u64) -> Result<(), Error> {
        if start % PAGE != 0 {
            return Err(Error::Unaligned);
        }
        let size = pages.checked_mul(PAGE).ok_or(Error::Overflow)?;
        let end = start.checked_add(size).ok_or(Error::Overflow)?;
        start = start.max(PAGE);
        if start >= end {
            return Ok(());
        }
        let index = self.regions[..self.len].partition_point(|r| r.start < start);
        if (index > 0 && self.regions[index - 1].end > start)
            || (index < self.len && self.regions[index].start < end)
        {
            return Err(Error::Overlap);
        }
        if self.len == N {
            return Err(Error::Full);
        }
        self.regions.copy_within(index..self.len, index + 1);
        self.regions[index] = Region { start, next: start, end };
        self.len += 1;
        Ok(())
    }

    pub fn available(&self) -> u64 {
        self.regions[..self.len].iter().map(|r| (r.end - r.next) / PAGE).sum()
    }

    pub fn take(&mut self) -> Option<u64> {
        let r = self.regions[..self.len].iter_mut().find(|r| r.next < r.end)?;
        let frame = r.next;
        r.next += PAGE;
        Some(frame)
    }
}
