#![allow(dead_code)]

pub const HEADER_SIZE: usize = 48;
pub const MANIFEST_BASE: usize = 78;
pub const CAPABILITY_SIZE: usize = 167;
pub const SIGNATURE_SIZE: usize = 64;
pub const APP_ID_OFFSET: usize = HEADER_SIZE + 2;
pub const SCHEMA_VERSION_OFFSET: usize = HEADER_SIZE;
pub const CAPABILITY_COUNT_OFFSET: usize = HEADER_SIZE + 76;
pub const FIRST_CAPABILITY_OFFSET: usize = HEADER_SIZE + MANIFEST_BASE;
pub const INPUT_SCHEMA_OFFSET: usize = FIRST_CAPABILITY_OFFSET + 32;
pub const INPUT_SCHEMA_VERSION_OFFSET: usize = FIRST_CAPABILITY_OFFSET + 64;

fn put_u16(bytes: &mut [u8], at: usize, value: u16) {
    bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_fixed(bytes: &mut [u8], at: usize, width: usize, value: &str) {
    assert!(!value.is_empty() && value.len() <= width);
    bytes[at..at + value.len()].copy_from_slice(value.as_bytes());
}

pub fn build_package(app_id: &str, capability_ids: &[&str]) -> Vec<u8> {
    let manifest_len = MANIFEST_BASE + capability_ids.len() * CAPABILITY_SIZE;
    let elf = b"\x7fELF\x02\x01";
    let elf_offset = HEADER_SIZE + manifest_len;
    let total_len = elf_offset + elf.len() + SIGNATURE_SIZE;
    let mut bytes = vec![0; total_len];

    bytes[..8].copy_from_slice(b"AIOSPKG\0");
    put_u16(&mut bytes, 8, 1);
    put_u16(&mut bytes, 10, HEADER_SIZE as u16);
    put_u32(&mut bytes, 12, total_len as u32);
    put_u32(&mut bytes, 16, HEADER_SIZE as u32);
    put_u32(&mut bytes, 20, manifest_len as u32);
    put_u32(&mut bytes, 24, elf_offset as u32);
    put_u32(&mut bytes, 28, elf.len() as u32);
    bytes[32..48].copy_from_slice(b"test-key-id-0001");

    put_u16(&mut bytes, HEADER_SIZE, 1);
    put_fixed(&mut bytes, APP_ID_OFFSET, 32, app_id);
    put_u16(&mut bytes, HEADER_SIZE + 34, 1);
    put_u16(&mut bytes, HEADER_SIZE + 36, 0);
    put_u16(&mut bytes, HEADER_SIZE + 38, 0);
    put_u16(&mut bytes, HEADER_SIZE + 40, 1);
    put_u16(&mut bytes, HEADER_SIZE + 42, 1);
    bytes[HEADER_SIZE + 44..HEADER_SIZE + 76].fill(0xa5);
    bytes[CAPABILITY_COUNT_OFFSET] = capability_ids.len() as u8;

    for (index, id) in capability_ids.iter().enumerate() {
        let record = FIRST_CAPABILITY_OFFSET + index * CAPABILITY_SIZE;
        put_fixed(&mut bytes, record, 32, id);
        put_fixed(&mut bytes, record + 32, 32, "text.v1");
        put_u16(&mut bytes, record + 64, 1);
        put_fixed(&mut bytes, record + 66, 32, "text.v1");
        put_u16(&mut bytes, record + 98, 1);
        bytes[record + 100] = 1;
        put_fixed(&mut bytes, record + 101, 16, "device.log");
        put_u16(&mut bytes, record + 165, 1);
    }
    bytes[elf_offset..elf_offset + elf.len()].copy_from_slice(elf);
    bytes[total_len - SIGNATURE_SIZE..].fill(0x5a);
    bytes
}

#[test]
fn fixture_layout_is_self_consistent() {
    let bytes = build_package("org.example.echo", &["echo.v1"]);
    assert_eq!(&bytes[..8], b"AIOSPKG\0");
    assert_eq!(u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize, bytes.len());
    assert_eq!(u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize, MANIFEST_BASE + CAPABILITY_SIZE);
}
