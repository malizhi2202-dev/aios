//! Bounded, read-only list of signed package blobs embedded in the boot ISO.

use crate::package_format::{PackageView, MAX_PACKAGE_BYTES};

pub const MAX_SOURCE_PACKAGES: usize = 2;
pub const CATALOG_HEADER_BYTES: usize = 16;
pub const CATALOG_RECORD_BYTES: usize = 8;
pub const MAX_CATALOG_BYTES: usize = CATALOG_HEADER_BYTES
    + MAX_SOURCE_PACKAGES * (CATALOG_RECORD_BYTES + MAX_PACKAGE_BYTES);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatalogError {
    Header,
    Count,
    Bounds,
    Checksum,
    Package,
    DuplicateApp,
    Trailing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackageCatalog<'a> {
    packages: [&'a [u8]; MAX_SOURCE_PACKAGES],
    count: usize,
}

impl<'a> PackageCatalog<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, CatalogError> {
        if bytes.len() < CATALOG_HEADER_BYTES || bytes.get(..8) != Some(b"AIOSCAT1") {
            return Err(CatalogError::Header);
        }
        let count = usize::from(bytes[8]);
        if !(1..=MAX_SOURCE_PACKAGES).contains(&count) {
            return Err(CatalogError::Count);
        }
        if bytes[9..CATALOG_HEADER_BYTES].iter().any(|byte| *byte != 0) {
            return Err(CatalogError::Header);
        }

        let mut packages = [&[][..]; MAX_SOURCE_PACKAGES];
        let mut cursor = CATALOG_HEADER_BYTES;
        for index in 0..count {
            let record_end = cursor.checked_add(CATALOG_RECORD_BYTES).ok_or(CatalogError::Bounds)?;
            let record = bytes.get(cursor..record_end).ok_or(CatalogError::Bounds)?;
            let length = u32::from_le_bytes(record[..4].try_into().map_err(|_| CatalogError::Bounds)?) as usize;
            let expected_crc = u32::from_le_bytes(record[4..8].try_into().map_err(|_| CatalogError::Bounds)?);
            if length == 0 || length > MAX_PACKAGE_BYTES {
                return Err(CatalogError::Bounds);
            }
            let end = record_end.checked_add(length).ok_or(CatalogError::Bounds)?;
            let package = bytes.get(record_end..end).ok_or(CatalogError::Bounds)?;
            if crc32(package) != expected_crc {
                return Err(CatalogError::Checksum);
            }
            let view = PackageView::parse(package).map_err(|_| CatalogError::Package)?;
            for prior in &packages[..index] {
                let prior_view = PackageView::parse(prior).map_err(|_| CatalogError::Package)?;
                if prior_view.app_id == view.app_id {
                    return Err(CatalogError::DuplicateApp);
                }
            }
            packages[index] = package;
            cursor = end;
        }
        if cursor != bytes.len() {
            return Err(CatalogError::Trailing);
        }
        Ok(Self { packages, count })
    }

    pub fn len(&self) -> usize { self.count }
    pub fn is_empty(&self) -> bool { self.count == 0 }
    pub fn get(&self, index: usize) -> Option<&'a [u8]> { self.packages.get(index).filter(|_| index < self.count).copied() }

    pub fn find_app(&self, app_id: &str) -> Option<(usize, &'a [u8])> {
        self.packages[..self.count].iter().enumerate().find_map(|(index, bytes)| {
            let package = PackageView::parse(bytes).ok()?;
            (package.app_id == app_id).then_some((index, *bytes))
        })
    }
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut value = u32::MAX;
    for byte in bytes {
        value ^= u32::from(*byte);
        for _ in 0..8 {
            value = (value >> 1) ^ (0xedb8_8320 & 0u32.wrapping_sub(value & 1));
        }
    }
    !value
}
