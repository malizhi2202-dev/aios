//! Host-only package serialization and signing; this module is not linked into UEFI images.

use crate::package_format::{PackageView, MAX_CAPABILITIES, MAX_PACKAGE_BYTES};
use alloc::{vec, vec::Vec};
use p256::ecdsa::{signature::Signer, Signature, SigningKey};
use sha2::{Digest, Sha256};

const HEADER_SIZE: usize = 48;
const MANIFEST_BASE_SIZE: usize = 78;
const CAPABILITY_RECORD_SIZE: usize = 167;
const SIGNATURE_SIZE: usize = 64;
const MAX_PERMISSIONS_PER_CAPABILITY: usize = 4;

pub struct CapabilityManifest<'a> {
    pub id: &'a str,
    pub input_schema: &'a str,
    pub input_schema_version: u16,
    pub output_schema: &'a str,
    pub output_schema_version: u16,
    pub requested_permissions: &'a [&'a str],
    pub side_effect_flags: u16,
}

pub struct PackageManifest<'a> {
    pub app_id: &'a str,
    pub app_version: [u16; 3],
    pub abi_min: u16,
    pub abi_max: u16,
    pub manifest_schema_version: u16,
    pub capabilities: &'a [CapabilityManifest<'a>],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuilderError {
    InvalidManifest,
    TooLarge,
    SigningKey,
}

pub fn build_signed_package(
    manifest: &PackageManifest<'_>,
    elf: &[u8],
    key_id: [u8; 16],
    private_key: &[u8; 32],
) -> Result<Vec<u8>, BuilderError> {
    if manifest.manifest_schema_version != 1
        || manifest.abi_min == 0
        || manifest.abi_max < manifest.abi_min
        || manifest.capabilities.len() > MAX_CAPABILITIES
        || elf.is_empty()
    {
        return Err(BuilderError::InvalidManifest);
    }
    let manifest_len = MANIFEST_BASE_SIZE
        .checked_add(
            manifest
                .capabilities
                .len()
                .checked_mul(CAPABILITY_RECORD_SIZE)
                .ok_or(BuilderError::TooLarge)?,
        )
        .ok_or(BuilderError::TooLarge)?;
    let elf_offset = HEADER_SIZE.checked_add(manifest_len).ok_or(BuilderError::TooLarge)?;
    let signature_offset = elf_offset.checked_add(elf.len()).ok_or(BuilderError::TooLarge)?;
    let total_len = signature_offset.checked_add(SIGNATURE_SIZE).ok_or(BuilderError::TooLarge)?;
    if total_len > MAX_PACKAGE_BYTES
        || total_len > u32::MAX as usize
        || manifest_len > u32::MAX as usize
        || elf.len() > u32::MAX as usize
    {
        return Err(BuilderError::TooLarge);
    }

    let mut bytes = vec![0u8; total_len];
    bytes[..8].copy_from_slice(b"AIOSPKG\0");
    put_u16(&mut bytes, 8, 1);
    put_u16(&mut bytes, 10, HEADER_SIZE as u16);
    put_u32(&mut bytes, 12, total_len as u32);
    put_u32(&mut bytes, 16, HEADER_SIZE as u32);
    put_u32(&mut bytes, 20, manifest_len as u32);
    put_u32(&mut bytes, 24, elf_offset as u32);
    put_u32(&mut bytes, 28, elf.len() as u32);
    bytes[32..48].copy_from_slice(&key_id);

    let manifest_at = HEADER_SIZE;
    put_u16(&mut bytes, manifest_at, manifest.manifest_schema_version);
    write_id(&mut bytes[manifest_at + 2..manifest_at + 34], manifest.app_id)?;
    put_u16(&mut bytes, manifest_at + 34, manifest.app_version[0]);
    put_u16(&mut bytes, manifest_at + 36, manifest.app_version[1]);
    put_u16(&mut bytes, manifest_at + 38, manifest.app_version[2]);
    put_u16(&mut bytes, manifest_at + 40, manifest.abi_min);
    put_u16(&mut bytes, manifest_at + 42, manifest.abi_max);
    let elf_digest = Sha256::digest(elf);
    bytes[manifest_at + 44..manifest_at + 76].copy_from_slice(&elf_digest);
    bytes[manifest_at + 76] = manifest.capabilities.len() as u8;

    for (index, capability) in manifest.capabilities.iter().enumerate() {
        if capability.input_schema_version == 0
            || capability.output_schema_version == 0
            || capability.requested_permissions.len() > MAX_PERMISSIONS_PER_CAPABILITY
        {
            return Err(BuilderError::InvalidManifest);
        }
        let record = manifest_at + MANIFEST_BASE_SIZE + index * CAPABILITY_RECORD_SIZE;
        write_id(&mut bytes[record..record + 32], capability.id)?;
        write_id(&mut bytes[record + 32..record + 64], capability.input_schema)?;
        put_u16(&mut bytes, record + 64, capability.input_schema_version);
        write_id(&mut bytes[record + 66..record + 98], capability.output_schema)?;
        put_u16(&mut bytes, record + 98, capability.output_schema_version);
        bytes[record + 100] = capability.requested_permissions.len() as u8;
        for (permission_index, permission) in capability.requested_permissions.iter().enumerate() {
            let start = record + 101 + permission_index * 16;
            write_id(&mut bytes[start..start + 16], permission)?;
        }
        put_u16(&mut bytes, record + 165, capability.side_effect_flags);
    }
    bytes[elf_offset..signature_offset].copy_from_slice(elf);

    let signing_key = SigningKey::from_slice(private_key).map_err(|_| BuilderError::SigningKey)?;
    let signed_end = signature_offset.checked_sub(elf.len()).ok_or(BuilderError::TooLarge)?;
    let mut signature: Signature = signing_key.sign(&bytes[..signed_end]);
    if let Some(low_s) = signature.normalize_s() {
        signature = low_s;
    }
    bytes[signature_offset..].copy_from_slice(signature.to_bytes().as_slice());
    PackageView::parse(&bytes).map_err(|_| BuilderError::InvalidManifest)?;
    Ok(bytes)
}

fn write_id(output: &mut [u8], value: &str) -> Result<(), BuilderError> {
    let input = value.as_bytes();
    let valid_char = |byte: u8| {
        byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'.' | b'_' | b'-')
    };
    if input.is_empty()
        || input.len() > output.len()
        || !input.iter().copied().all(valid_char)
        || (!input[0].is_ascii_lowercase() && !input[0].is_ascii_digit())
        || (!input[input.len() - 1].is_ascii_lowercase() && !input[input.len() - 1].is_ascii_digit())
    {
        return Err(BuilderError::InvalidManifest);
    }
    output.fill(0);
    output[..input.len()].copy_from_slice(input);
    Ok(())
}

fn put_u16(bytes: &mut [u8], at: usize, value: u16) {
    bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}
