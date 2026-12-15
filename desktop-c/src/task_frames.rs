//! Bounded task-only physical frame pool; all reservations come from one
//! bootstrap allocator covering disjoint physical memory.
use crate::memory::Frames;

#[derive(Debug, PartialEq, Eq)]
pub enum Error { InvalidCount, Exhausted, WrongPool }

pub struct TaskPool<const N: usize> {
    frames: [u64; N],
    used: [bool; N],
    available: usize,
}

/// Unique ownership; must be returned after the CPU no longer uses the mappings.
#[must_use]
#[derive(Debug, PartialEq, Eq)]
pub struct Lease<const CAP: usize> {
    addresses: [u64; CAP],
    indices: [usize; CAP],
    count: usize,
    pool_key: u64,
}

impl<const CAP: usize> Lease<CAP> {
    pub fn addresses(&self) -> &[u64] { &self.addresses[..self.count] }
}

impl<const N: usize> TaskPool<N> {
    pub fn reserve<const M: usize>(source: &mut Frames<M>) -> Result<Self, Error> {
        if N == 0 { return Err(Error::InvalidCount); }
        if source.available() < N as u64 { return Err(Error::Exhausted); }
        let frames = core::array::from_fn(|_| source.take().expect("preflighted bootstrap capacity"));
        Ok(Self { frames, used: [false; N], available: N })
    }

    pub fn available(&self) -> usize { self.available }

    pub fn acquire<const CAP: usize>(&mut self, count: usize) -> Result<Lease<CAP>, Error> {
        if count == 0 || count > CAP { return Err(Error::InvalidCount); }
        if count > self.available { return Err(Error::Exhausted); }
        let mut lease = Lease {
            addresses: [0; CAP], indices: [0; CAP], count, pool_key: self.frames[0],
        };
        let mut pos = 0;
        for (slot, used) in self.used.iter_mut().enumerate() {
            if !*used {
                *used = true;
                lease.indices[pos] = slot;
                lease.addresses[pos] = self.frames[slot];
                pos += 1;
                if pos == count { break; }
            }
        }
        assert_eq!(pos, count);
        self.available -= count;
        Ok(lease)
    }

    pub fn release<const CAP: usize>(
        &mut self, lease: Lease<CAP>,
    ) -> Result<(), (Error, Lease<CAP>)> {
        if lease.pool_key != self.frames[0] || (0..lease.count).any(|i| {
            let slot = lease.indices[i];
            self.frames.get(slot) != Some(&lease.addresses[i]) || !self.used[slot]
        }) {
            return Err((Error::WrongPool, lease));
        }
        for &slot in &lease.indices[..lease.count] { self.used[slot] = false; }
        self.available += lease.count;
        Ok(())
    }
}

