/// Bounded, allocation-free parser for the canonical M2.3 package envelope.

pub const MAX_PACKAGE_BYTES: usize = 240 * 1024;
pub const MAX_CAPABILITIES: usize = 8;
pub const MAX_PERMISSIONS_PER_CAPABILITY: usize = 4;

const HEADER_SIZE: usize = 48;
const MANIFEST_BASE_SIZE: usize = 78;
const CAPABILITY_RECORD_SIZE: usize = 167;
const SIGNATURE_SIZE: usize = 64;
const APP_ID_SIZE: usize = 32;
const SCHEMA_ID_SIZE: usize = 32;
const PERMISSION_ID_SIZE: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackageError {
    Header,
    UnsupportedVersion,
    Length,
    Bounds,
    Manifest,
    Identifier,
    DuplicateCapability,
    DuplicatePermission,
    CapabilityLimit,
    PermissionLimit,
    Schema,
    AbiRange,
}

/// A validated view into one canonical package object. All slices borrow the
/// caller's immutable package bytes; parsing performs no allocation.
#[derive(Debug)]
pub struct PackageView<'a> {
    pub app_id: &'a str,
    pub app_version: [u16; 3],
    pub abi_min: u16,
    pub abi_max: u16,
    pub manifest_schema_version: u16,
    pub elf: &'a [u8],
    pub elf_sha256: &'a [u8; 32],
    pub key_id: &'a [u8; 16],
    pub signature: &'a [u8; SIGNATURE_SIZE],
    signed_header_manifest: &'a [u8],
    capability_records: &'a [u8],
    capability_count: usize,
}

impl<'a> PackageView<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, PackageError> {
        if bytes.len() > MAX_PACKAGE_BYTES {
            return Err(PackageError::Length);
        }
        let header = bytes.get(..HEADER_SIZE).ok_or(PackageError::Header)?;
        if &header[..8] != b"AIOSPKG\0" {
            return Err(PackageError::Header);
        }
        if read_u16(header, 8) != 1 {
            return Err(PackageError::UnsupportedVersion);
        }
        if read_u16(header, 10) as usize != HEADER_SIZE
            || read_u32(header, 16) as usize != HEADER_SIZE
        {
            return Err(PackageError::Header);
        }

        let declared_len = read_u32(header, 12) as usize;
        if declared_len > MAX_PACKAGE_BYTES || declared_len != bytes.len() {
            return Err(PackageError::Length);
        }
        let manifest_offset = read_u32(header, 16) as usize;
        let manifest_len = usize::try_from(read_u32(header, 20)).map_err(|_| PackageError::Bounds)?;
        let elf_offset = usize::try_from(read_u32(header, 24)).map_err(|_| PackageError::Bounds)?;
        let elf_len = usize::try_from(read_u32(header, 28)).map_err(|_| PackageError::Bounds)?;
        let manifest_end = manifest_offset.checked_add(manifest_len).ok_or(PackageError::Bounds)?;
        if manifest_end != elf_offset {
            return Err(PackageError::Header);
        }
        let elf_end = elf_offset.checked_add(elf_len).ok_or(PackageError::Bounds)?;
        let signature_offset = declared_len.checked_sub(SIGNATURE_SIZE).ok_or(PackageError::Bounds)?;
        if elf_len == 0 || elf_end != signature_offset || signature_offset < manifest_end {
            return Err(PackageError::Bounds);
        }

        let manifest = bytes.get(manifest_offset..manifest_end).ok_or(PackageError::Bounds)?;
        if manifest.len() < MANIFEST_BASE_SIZE {
            return Err(PackageError::Manifest);
        }
        let manifest_schema_version = read_u16(manifest, 0);
        if manifest_schema_version != 1 {
            return Err(PackageError::Schema);
        }
        let app_id = parse_id(&manifest[2..2 + APP_ID_SIZE])?;
        let app_version = [read_u16(manifest, 34), read_u16(manifest, 36), read_u16(manifest, 38)];
        let abi_min = read_u16(manifest, 40);
        let abi_max = read_u16(manifest, 42);
        if abi_min == 0 || abi_max < abi_min {
            return Err(PackageError::AbiRange);
        }
        let elf_sha256 = <&[u8; 32]>::try_from(&manifest[44..76]).map_err(|_| PackageError::Manifest)?;
        let capability_count = usize::from(manifest[76]);
        if capability_count > MAX_CAPABILITIES {
            return Err(PackageError::CapabilityLimit);
        }
        if manifest[77] != 0 {
            return Err(PackageError::Manifest);
        }
        let records_len = capability_count
            .checked_mul(CAPABILITY_RECORD_SIZE)
            .ok_or(PackageError::Bounds)?;
        let expected_manifest_len = MANIFEST_BASE_SIZE
            .checked_add(records_len)
            .ok_or(PackageError::Bounds)?;
        if manifest_len != expected_manifest_len {
            return Err(PackageError::Manifest);
        }

        let capability_records = &manifest[MANIFEST_BASE_SIZE..];
        for index in 0..capability_count {
            let start = index * CAPABILITY_RECORD_SIZE;
            let record = &capability_records[start..start + CAPABILITY_RECORD_SIZE];
            let id = parse_id(&record[..SCHEMA_ID_SIZE])?;
            let _input_schema = parse_id(&record[32..64])?;
            let _output_schema = parse_id(&record[66..98])?;
            if read_u16(record, 64) == 0 || read_u16(record, 98) == 0 {
                return Err(PackageError::Schema);
            }
            let permission_count = usize::from(record[100]);
            if permission_count > MAX_PERMISSIONS_PER_CAPABILITY {
                return Err(PackageError::PermissionLimit);
            }
            let mut prior_permissions: [&str; MAX_PERMISSIONS_PER_CAPABILITY] =
                [""; MAX_PERMISSIONS_PER_CAPABILITY];
            for permission_index in 0..MAX_PERMISSIONS_PER_CAPABILITY {
                let begin = 101 + permission_index * PERMISSION_ID_SIZE;
                let permission_bytes = &record[begin..begin + PERMISSION_ID_SIZE];
                if permission_index < permission_count {
                    let permission = parse_id(permission_bytes)?;
                    if prior_permissions[..permission_index].contains(&permission) {
                        return Err(PackageError::DuplicatePermission);
                    }
                    prior_permissions[permission_index] = permission;
                } else if permission_bytes.iter().any(|byte| *byte != 0) {
                    return Err(PackageError::Manifest);
                }
            }
            for prior_index in 0..index {
                let prior_start = prior_index * CAPABILITY_RECORD_SIZE;
                let prior = &capability_records[prior_start..prior_start + CAPABILITY_RECORD_SIZE];
                if parse_id(&prior[..SCHEMA_ID_SIZE])? == id {
                    return Err(PackageError::DuplicateCapability);
                }
            }
        }

        let elf = bytes.get(elf_offset..elf_end).ok_or(PackageError::Bounds)?;
        let key_id = <&[u8; 16]>::try_from(&header[32..48]).map_err(|_| PackageError::Header)?;
        let signature = <&[u8; SIGNATURE_SIZE]>::try_from(&bytes[signature_offset..])
            .map_err(|_| PackageError::Bounds)?;
        Ok(Self {
            app_id,
            app_version,
            abi_min,
            abi_max,
            manifest_schema_version,
            elf,
            elf_sha256,
            key_id,
            signature,
            signed_header_manifest: &bytes[..manifest_end],
            capability_records,
            capability_count,
        })
    }

    /// Canonical header plus manifest. The manifest contains the ELF digest,
    /// so signing this slice binds the executable without copying it.
    pub fn signed_header_manifest(&self) -> &'a [u8] {
        self.signed_header_manifest
    }

    pub fn capabilities(&self) -> CapabilityIter<'a> {
        CapabilityIter {
            records: self.capability_records,
            next: 0,
            count: self.capability_count,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CapabilityView<'a> {
    pub id: &'a str,
    pub input_schema: &'a str,
    pub input_schema_version: u16,
    pub output_schema: &'a str,
    pub output_schema_version: u16,
    pub side_effect_flags: u16,
    permissions: &'a [u8],
    permission_count: usize,
}

impl<'a> CapabilityView<'a> {
    pub fn permissions(&self) -> PermissionIter<'a> {
        PermissionIter {
            bytes: self.permissions,
            next: 0,
            count: self.permission_count,
        }
    }
}

pub struct CapabilityIter<'a> {
    records: &'a [u8],
    next: usize,
    count: usize,
}

impl<'a> Iterator for CapabilityIter<'a> {
    type Item = CapabilityView<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next >= self.count {
            return None;
        }
        let start = self.next.checked_mul(CAPABILITY_RECORD_SIZE)?;
        let record = self.records.get(start..start.checked_add(CAPABILITY_RECORD_SIZE)?)?;
        self.next += 1;
        Some(CapabilityView {
            id: parse_id(&record[..SCHEMA_ID_SIZE]).ok()?,
            input_schema: parse_id(&record[32..64]).ok()?,
            input_schema_version: read_u16(record, 64),
            output_schema: parse_id(&record[66..98]).ok()?,
            output_schema_version: read_u16(record, 98),
            side_effect_flags: read_u16(record, 165),
            permissions: &record[101..165],
            permission_count: usize::from(record[100]),
        })
    }
}

pub struct PermissionIter<'a> {
    bytes: &'a [u8],
    next: usize,
    count: usize,
}

impl<'a> Iterator for PermissionIter<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next >= self.count {
            return None;
        }
        let start = self.next.checked_mul(PERMISSION_ID_SIZE)?;
        let end = start.checked_add(PERMISSION_ID_SIZE)?;
        let value = parse_id(self.bytes.get(start..end)?).ok()?;
        self.next += 1;
        Some(value)
    }
}

fn parse_id(bytes: &[u8]) -> Result<&str, PackageError> {
    let end = bytes.iter().position(|byte| *byte == 0).unwrap_or(bytes.len());
    if end == 0 || bytes[end..].iter().any(|byte| *byte != 0) {
        return Err(PackageError::Identifier);
    }
    let value = core::str::from_utf8(&bytes[..end]).map_err(|_| PackageError::Identifier)?;
    let valid_char = |byte: u8| {
        byte.is_ascii_lowercase()
            || byte.is_ascii_digit()
            || matches!(byte, b'.' | b'_' | b'-')
    };
    if !bytes[..end].iter().copied().all(valid_char)
        || (!bytes[0].is_ascii_lowercase() && !bytes[0].is_ascii_digit())
        || (!bytes[end - 1].is_ascii_lowercase() && !bytes[end - 1].is_ascii_digit())
    {
        return Err(PackageError::Identifier);
    }
    Ok(value)
}

fn read_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}