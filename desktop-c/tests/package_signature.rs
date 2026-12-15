use aios::package_builder::{build_signed_package, CapabilityManifest, PackageManifest};
use aios::package_format::PackageView;
use aios::package_signature::{SignatureError, TrustStore, TEST_KEY_ID};

const PRIVATE_KEY_HEX: &str = include_str!("fixtures/test-signing-key.hex");
const ELF: &[u8] = b"ring3-provider-test-image";
const SIGNATURE_SIZE: usize = 64;

fn decode_key(hex: &str) -> [u8; 32] {
    let mut key = [0; 32];
    let bytes = hex.trim().as_bytes();
    assert_eq!(bytes.len(), 64);
    for (index, pair) in bytes.chunks_exact(2).enumerate() {
        let digit = |byte: u8| match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            _ => panic!("invalid test key hex"),
        };
        key[index] = (digit(pair[0]) << 4) | digit(pair[1]);
    }
    key
}

fn manifest<'a>() -> PackageManifest<'a> {
    PackageManifest {
        app_id: "org.example.signed",
        app_version: [1, 2, 3],
        abi_min: 1,
        abi_max: 2,
        manifest_schema_version: 1,
        capabilities: &[CapabilityManifest {
            id: "echo.v1",
            input_schema: "text.v1",
            input_schema_version: 1,
            output_schema: "text.v1",
            output_schema_version: 1,
            requested_permissions: &["device.log"],
            side_effect_flags: 1,
        }],
    }
}

fn signed_package(key: &[u8; 32]) -> Vec<u8> {
    build_signed_package(&manifest(), ELF, TEST_KEY_ID, key).unwrap()
}

fn verify(bytes: &[u8]) -> Result<(), SignatureError> {
    let package = PackageView::parse(bytes).unwrap();
    TrustStore::test_store().verify(&package)
}

#[test]
fn verifies_package_signed_by_the_pinned_test_key() {
    let bytes = signed_package(&decode_key(PRIVATE_KEY_HEX));
    assert_eq!(verify(&bytes), Ok(()));
}

#[test]
fn rejects_unknown_key_id_before_signature_verification() {
    let mut bytes = signed_package(&decode_key(PRIVATE_KEY_HEX));
    bytes[32] ^= 0x40;
    assert_eq!(verify(&bytes), Err(SignatureError::UnknownKey));
}

#[test]
fn rejects_manifest_tampering_even_when_framing_remains_valid() {
    let mut bytes = signed_package(&decode_key(PRIVATE_KEY_HEX));
    bytes[48 + 34] ^= 1;
    assert_eq!(verify(&bytes), Err(SignatureError::InvalidSignature));
}

#[test]
fn rejects_payload_tampering_by_hash_before_dispatch() {
    let mut bytes = signed_package(&decode_key(PRIVATE_KEY_HEX));
    let elf_offset = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
    bytes[elf_offset + 3] ^= 0x80;
    assert_eq!(verify(&bytes), Err(SignatureError::PayloadHash));
}

#[test]
fn rejects_package_signed_by_an_untrusted_private_key() {
    let bytes = signed_package(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2]);
    assert_eq!(verify(&bytes), Err(SignatureError::InvalidSignature));
}

#[test]
fn rejects_zero_or_out_of_range_signature_scalars() {
    let mut bytes = signed_package(&decode_key(PRIVATE_KEY_HEX));
    let signature_at = bytes.len() - SIGNATURE_SIZE;
    bytes[signature_at..signature_at + 32].fill(0);
    assert_eq!(verify(&bytes), Err(SignatureError::SignatureEncoding));
}

#[test]
fn rejects_noncanonical_high_s_signatures() {
    let mut bytes = signed_package(&decode_key(PRIVATE_KEY_HEX));
    let signature_at = bytes.len() - SIGNATURE_SIZE;
    let high_s = decode_key("ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632550");
    bytes[signature_at + 32..].copy_from_slice(&high_s);
    assert_eq!(verify(&bytes), Err(SignatureError::NonCanonicalSignature));
}

#[test]
fn rejects_der_like_bytes_as_the_wrong_fixed_width_signature_form() {
    let mut bytes = signed_package(&decode_key(PRIVATE_KEY_HEX));
    let signature_at = bytes.len() - SIGNATURE_SIZE;
    bytes[signature_at..].fill(0);
    bytes[signature_at..signature_at + 4].copy_from_slice(&[0x30, 0x3e, 0x02, 0x1c]);
    assert_eq!(verify(&bytes), Err(SignatureError::SignatureEncoding));
}
