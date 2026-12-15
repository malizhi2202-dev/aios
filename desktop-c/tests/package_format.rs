#[path = "package_fixtures.rs"]
mod fixtures;

use aios::package_format::{PackageError, PackageView, MAX_CAPABILITIES, MAX_PACKAGE_BYTES};

fn reject(bytes: &[u8], expected: PackageError) {
    assert_eq!(PackageView::parse(bytes).unwrap_err(), expected);
}

#[test]
fn parses_canonical_package_and_borrows_its_fields() {
    let bytes = fixtures::build_package("org.example.echo", &["echo.v1"]);
    let package = PackageView::parse(&bytes).unwrap();
    assert_eq!(package.app_id, "org.example.echo");
    assert_eq!(package.app_version, [1, 0, 0]);
    assert_eq!((package.abi_min, package.abi_max), (1, 1));
    assert_eq!(package.manifest_schema_version, 1);
    assert_eq!(package.elf, b"\x7fELF\x02\x01");
    assert_eq!(package.elf_sha256, &[0xa5; 32]);
    assert_eq!(package.key_id, b"test-key-id-0001");
    assert_eq!(package.signature, &[0x5a; 64]);
    let capabilities: Vec<_> = package.capabilities().collect();
    assert_eq!(capabilities.len(), 1);
    assert_eq!(capabilities[0].id, "echo.v1");
    assert_eq!(capabilities[0].input_schema, "text.v1");
    assert_eq!(capabilities[0].input_schema_version, 1);
    assert_eq!(capabilities[0].output_schema, "text.v1");
    assert_eq!(capabilities[0].output_schema_version, 1);
    assert_eq!(capabilities[0].permissions().collect::<Vec<_>>(), ["device.log"]);
    assert_eq!(capabilities[0].side_effect_flags, 1);
}

#[test]
fn rejects_bad_magic_and_unsupported_format() {
    let mut bytes = fixtures::build_package("org.example.echo", &["echo.v1"]);
    bytes[0] ^= 0x80;
    reject(&bytes, PackageError::Header);

    let mut bytes = fixtures::build_package("org.example.echo", &["echo.v1"]);
    bytes[8..10].copy_from_slice(&2u16.to_le_bytes());
    reject(&bytes, PackageError::UnsupportedVersion);
}

#[test]
fn rejects_every_truncated_prefix() {
    let bytes = fixtures::build_package("org.example.echo", &["echo.v1"]);
    for len in 0..bytes.len() {
        assert!(PackageView::parse(&bytes[..len]).is_err(), "accepted prefix length {len}");
    }
}

#[test]
fn rejects_oversized_lengths_before_parsing_payload() {
    let mut bytes = fixtures::build_package("org.example.echo", &["echo.v1"]);
    bytes[12..16].copy_from_slice(&((MAX_PACKAGE_BYTES as u32) + 1).to_le_bytes());
    reject(&bytes, PackageError::Length);
    let oversized = vec![0; MAX_PACKAGE_BYTES + 1];
    reject(&oversized, PackageError::Length);
}

#[test]
fn rejects_noncanonical_offsets_and_out_of_bounds_payload_lengths() {
    let mut bytes = fixtures::build_package("org.example.echo", &["echo.v1"]);
    bytes[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
    reject(&bytes, PackageError::Header);

    let mut bytes = fixtures::build_package("org.example.echo", &["echo.v1"]);
    bytes[28..32].copy_from_slice(&u32::MAX.to_le_bytes());
    reject(&bytes, PackageError::Bounds);

    let mut bytes = fixtures::build_package("org.example.echo", &["echo.v1"]);
    bytes[16..20].copy_from_slice(&49u32.to_le_bytes());
    reject(&bytes, PackageError::Header);
}

#[test]
fn rejects_trailing_bytes_and_declared_length_mismatch() {
    let mut bytes = fixtures::build_package("org.example.echo", &["echo.v1"]);
    bytes.push(0);
    reject(&bytes, PackageError::Length);
}

#[test]
fn rejects_invalid_ids_and_noncanonical_padding() {
    let mut bytes = fixtures::build_package("org.example.echo", &["echo.v1"]);
    bytes[fixtures::APP_ID_OFFSET] = b'!';
    reject(&bytes, PackageError::Identifier);

    let mut bytes = fixtures::build_package("org.example.echo", &["echo.v1"]);
    let id_end = fixtures::APP_ID_OFFSET + "org.example.echo".len();
    bytes[id_end + 1] = b'x';
    reject(&bytes, PackageError::Identifier);

    let mut bytes = fixtures::build_package("org.example.echo", &["echo.v1"]);
    bytes[fixtures::FIRST_CAPABILITY_OFFSET] = b'!';
    reject(&bytes, PackageError::Identifier);
}

#[test]
fn rejects_duplicate_capabilities_and_excessive_capability_count() {
    let duplicate = fixtures::build_package("org.example.echo", &["echo.v1", "echo.v1"]);
    reject(&duplicate, PackageError::DuplicateCapability);

    let mut bytes = fixtures::build_package("org.example.echo", &["echo.v1"]);
    bytes[fixtures::CAPABILITY_COUNT_OFFSET] = (MAX_CAPABILITIES + 1) as u8;
    reject(&bytes, PackageError::CapabilityLimit);
}

#[test]
fn rejects_invalid_schema_metadata_and_permission_records() {
    let mut bytes = fixtures::build_package("org.example.echo", &["echo.v1"]);
    bytes[fixtures::SCHEMA_VERSION_OFFSET..fixtures::SCHEMA_VERSION_OFFSET + 2]
        .copy_from_slice(&0u16.to_le_bytes());
    reject(&bytes, PackageError::Schema);

    let mut bytes = fixtures::build_package("org.example.echo", &["echo.v1"]);
    bytes[fixtures::INPUT_SCHEMA_VERSION_OFFSET..fixtures::INPUT_SCHEMA_VERSION_OFFSET + 2]
        .copy_from_slice(&0u16.to_le_bytes());
    reject(&bytes, PackageError::Schema);

    let mut bytes = fixtures::build_package("org.example.echo", &["echo.v1"]);
    let permission_count = fixtures::FIRST_CAPABILITY_OFFSET + 100;
    bytes[permission_count] = 5;
    reject(&bytes, PackageError::PermissionLimit);
}

#[test]
fn rejects_invalid_abi_ranges_and_elf_bounds() {
    let mut bytes = fixtures::build_package("org.example.echo", &["echo.v1"]);
    bytes[fixtures::HEADER_SIZE + 40..fixtures::HEADER_SIZE + 42]
        .copy_from_slice(&2u16.to_le_bytes());
    bytes[fixtures::HEADER_SIZE + 42..fixtures::HEADER_SIZE + 44]
        .copy_from_slice(&1u16.to_le_bytes());
    reject(&bytes, PackageError::AbiRange);

    let mut bytes = fixtures::build_package("org.example.echo", &["echo.v1"]);
    bytes[28..32].copy_from_slice(&u32::MAX.to_le_bytes());
    reject(&bytes, PackageError::Bounds);
}
