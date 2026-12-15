#[path = "support/package_sdk.rs"]
mod package_sdk;

use aios::package_catalog::{PackageCatalog, CatalogError, MAX_CATALOG_BYTES};
use package_sdk::package;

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

fn catalog(packages: &[Vec<u8>]) -> Vec<u8> {
    let mut bytes = b"AIOSCAT1".to_vec();
    bytes.push(packages.len() as u8);
    bytes.extend([0; 7]);
    for package in packages {
        bytes.extend((package.len() as u32).to_le_bytes());
        bytes.extend(crc32(package).to_le_bytes());
        bytes.extend(package);
    }
    bytes
}

fn sample(app_id: &str, capability: &str) -> Vec<u8> {
    package(app_id, [1, 0, 0], capability, &["device.log"], 1, 1, 1, "text.v1", 1, "text.v1", 1)
}

#[test]
fn parses_two_bounded_packages_as_borrowed_read_only_slices() {
    let first = sample("org.example.alpha", "alpha.echo.v1");
    let second = sample("org.example.beta", "beta.echo.v1");
    let bytes = catalog(&[first.clone(), second.clone()]);
    let parsed = PackageCatalog::parse(&bytes).unwrap();
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed.get(0).unwrap(), first);
    assert_eq!(parsed.get(1).unwrap(), second);
    assert!(parsed.get(2).is_none());
}

#[test]
fn rejects_invalid_count_lengths_checksum_padding_and_trailing_data() {
    let valid = catalog(&[sample("org.example.alpha", "alpha.echo.v1")]);
    let mut bad = valid.clone();
    bad[8] = 3;
    assert_eq!(PackageCatalog::parse(&bad), Err(CatalogError::Count));

    let mut bad = valid.clone();
    bad[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(PackageCatalog::parse(&bad), Err(CatalogError::Bounds));

    let mut bad = valid.clone();
    bad[20] ^= 1;
    assert_eq!(PackageCatalog::parse(&bad), Err(CatalogError::Checksum));

    let mut bad = valid.clone();
    bad[9] = 1;
    assert_eq!(PackageCatalog::parse(&bad), Err(CatalogError::Header));

    let mut bad = valid;
    bad.push(0);
    assert_eq!(PackageCatalog::parse(&bad), Err(CatalogError::Trailing));
    assert!(MAX_CATALOG_BYTES > 2 * 240 * 1024);
}

#[test]
fn rejects_duplicate_app_ids_and_malformed_package_payloads() {
    let duplicate = sample("org.example.alpha", "first.v1");
    let duplicate_again = sample("org.example.alpha", "second.v1");
    assert_eq!(
        PackageCatalog::parse(&catalog(&[duplicate, duplicate_again])),
        Err(CatalogError::DuplicateApp),
    );

    assert_eq!(
        PackageCatalog::parse(&catalog(&[b"not a package".to_vec()])),
        Err(CatalogError::Package),
    );
}
