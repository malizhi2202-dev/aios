//! Privileged core of a two-sector record store per workspace.
//! The caller identity must come from the trusted scheduler, never request
//! bytes. Layout must remain stable across reboots and must never be reused
//! for a different workspace without a separate verified erase/migration.
use crate::{block::{BlockWrite, DeviceFence}, journal::{self, Journal, PAYLOAD, Record}};

#[derive(Clone, Copy)]
pub struct Region {
    pub owner: u64,
    pub first: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Layout,
    Denied,
    NeedsReset,
    Journal(journal::Error),
}

pub struct Store<'a, D> {
    device: &'a mut D,
    regions: &'a [Region],
    needs_reset: bool,
    shared_fence: Option<&'a mut DeviceFence>,
}

impl<'a, D: BlockWrite> Store<'a, D> {
    fn validate_layout(device: &D, regions: &[Region]) -> Result<(), Error> {
        if regions.is_empty() { return Err(Error::Layout); }
        for (i, region) in regions.iter().enumerate() {
            if region.owner == 0
                || region.first.checked_add(2).is_none_or(|end| end > device.sectors())
                || regions[..i].iter().any(|other| {
                    other.owner == region.owner || other.first.abs_diff(region.first) < 2
                })
            {
                return Err(Error::Layout);
            }
        }
        Ok(())
    }

    /// The privileged owner must not drop and recreate this store to bypass a
    /// fence. Only reconstruct after a verified reset of the backend.
    pub fn new(device: &'a mut D, regions: &'a [Region]) -> Result<Self, Error> {
        Self::validate_layout(device, regions)?;
        Ok(Self { device, regions, needs_reset: false, shared_fence: None })
    }

    /// Construct a serialized journal view that shares the backend fence with
    /// other stores. On any uncertain write/flush, every view is blocked.
    pub fn new_with_fence(
        device: &'a mut D,
        regions: &'a [Region],
        shared_fence: &'a mut DeviceFence,
    ) -> Result<Self, Error> {
        Self::validate_layout(device, regions)?;
        Ok(Self { device, regions, needs_reset: false, shared_fence: Some(shared_fence) })
    }

    fn authorize(&self, trusted_caller: u64, requested: u64) -> Result<u64, Error> {
        if trusted_caller != requested { return Err(Error::Denied); }
        let first = self.regions.iter().find(|r| r.owner == trusted_caller)
            .ok_or(Error::Denied)?.first;
        if self.needs_reset || self.shared_fence.as_ref().is_some_and(|fence| fence.needs_reset()) {
            return Err(Error::NeedsReset);
        }
        Ok(first)
    }

    pub fn read(&mut self, trusted_caller: u64, requested: u64) -> Result<Option<Record>, Error> {
        let first = self.authorize(trusted_caller, requested)?;
        Journal::new(self.device, first).and_then(|mut j| j.recover()).map_err(Error::Journal)
    }

    pub fn commit(&mut self, trusted_caller: u64, requested: u64, payload: &[u8; PAYLOAD]) -> Result<u64, Error> {
        let first = self.authorize(trusted_caller, requested)?;
        let mut journal = Journal::new(self.device, first).map_err(Error::Journal)?;
        let result = journal.commit(payload);
        if journal.needs_reset() {
            self.needs_reset = true;
            if let Some(fence) = self.shared_fence.as_mut() { fence.mark_needs_reset(); }
        }
        result.map_err(Error::Journal)
    }
}
