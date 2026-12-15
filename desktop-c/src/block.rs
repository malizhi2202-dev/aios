//! Read-only, 512-byte sector views for explicit virtual devices.
pub const SECTOR: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Bounds,
    Device,
    Timeout,
    Unsupported,
}

pub trait BlockRead {
    fn sectors(&self) -> u64;
    fn read_sector(&mut self, lba: u64, dst: &mut [u8; SECTOR]) -> Result<(), Error>;
}

pub struct View<'a, D> {
    device: &'a mut D,
    base: u64,
    count: u64,
}
impl<'a, D: BlockRead> View<'a, D> {
    pub fn new(device: &'a mut D, base: u64, count: u64) -> Result<Self, Error> {
        let end = base.checked_add(count).ok_or(Error::Bounds)?;
        if count == 0 || end > device.sectors() {
            return Err(Error::Bounds);
        }
        Ok(Self { device, base, count })
    }
}
impl<D: BlockRead> BlockRead for View<'_, D> {
    fn sectors(&self) -> u64 { self.count }

    fn read_sector(&mut self, lba: u64, dst: &mut [u8; SECTOR]) -> Result<(), Error> {
        if lba >= self.count { return Err(Error::Bounds); }
        let absolute = self.base.checked_add(lba).ok_or(Error::Bounds)?;
        if absolute >= self.device.sectors() { return Err(Error::Bounds); }
        let mut scratch = [0; SECTOR];
        self.device.read_sector(absolute, &mut scratch)?;
        dst.copy_from_slice(&scratch);
        Ok(())
    }
}

/// Exclusive write backend. A successful flush must make all prior accepted
/// writes durable. A write or flush error may leave the addressed sector torn
/// or fully written. Unrelated sectors must not be modified by either call.
pub trait BlockWrite: BlockRead {
    fn write_sector(&mut self, lba: u64, src: &[u8; SECTOR]) -> Result<(), Error>;
    fn flush(&mut self) -> Result<(), Error>;
}

/// Supervisor-owned fence shared by serialized stores that use one backend.
/// Clear it only after the backend has been reset and journal recovery has
/// been checked; dropping and reopening a store is not a reset.
#[derive(Debug, Default)]
pub struct DeviceFence {
    needs_reset: bool,
}

impl DeviceFence {
    pub const fn new() -> Self { Self { needs_reset: false } }

    pub const fn needs_reset(&self) -> bool { self.needs_reset }

    /// The caller asserts that the backend was reset and recovered state was
    /// verified before stores are allowed to mutate it again.
    pub fn clear_after_verified_reset(&mut self) { self.needs_reset = false; }

    pub(crate) fn mark_needs_reset(&mut self) { self.needs_reset = true; }
}
