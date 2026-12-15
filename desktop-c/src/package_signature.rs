//! Pinned-key verification for canonical P-256/SHA-256 package signatures.

use crate::package_format::PackageView;
use p256::ecdsa::{signature::Verifier, Signature, VerifyingKey};
use sha2::{Digest, Sha256};

pub const TEST_KEY_ID: [u8; 16] = *b"test-key-id-0001";
pub const TEST_PUBLIC_KEY: [u8; 65] = [
    0x04,
    0x6b, 0x17, 0xd1, 0xf2, 0xe1, 0x2c, 0x42, 0x47, 0xf8, 0xbc, 0xe6, 0xe5, 0x63, 0xa4,
    0x40, 0xf2, 0x77, 0x03, 0x7d, 0x81, 0x2d, 0xeb, 0x33, 0xa0, 0xf4, 0xa1, 0x39, 0x45,
    0xd8, 0x98, 0xc2, 0x96, 0x4f, 0xe3, 0x42, 0xe2, 0xfe, 0x1a, 0x7f, 0x9b, 0x8e, 0xe7,
    0xeb, 0x4a, 0x7c, 0x0f, 0x9e, 0x16, 0x2b, 0xce, 0x33, 0x57, 0x6b, 0x31, 0x5e, 0xce,
    0xcb, 0xb6, 0x40, 0x68, 0x37, 0xbf, 0x51, 0xf5,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignatureError {
    UnknownKey,
    PayloadHash,
    PublicKey,
    SignatureEncoding,
    NonCanonicalSignature,
    InvalidSignature,
}

#[derive(Debug, Clone, Copy)]
pub struct TrustedKey<'a> {
    pub key_id: [u8; 16],
    pub sec1_public_key: &'a [u8],
}

pub struct TrustStore<'a> {
    keys: &'a [TrustedKey<'a>],
}

impl<'a> TrustStore<'a> {
    pub fn new(keys: &'a [TrustedKey<'a>]) -> Self {
        Self { keys }
    }

    pub fn test_store() -> TrustStore<'static> {
        static TEST_KEYS: [TrustedKey<'static>; 1] = [TrustedKey {
            key_id: TEST_KEY_ID,
            sec1_public_key: &TEST_PUBLIC_KEY,
        }];
        TrustStore { keys: &TEST_KEYS }
    }

    pub fn verify(&self, package: &PackageView<'_>) -> Result<(), SignatureError> {
        let key = self.keys.iter().find(|key| key.key_id == *package.key_id).ok_or(SignatureError::UnknownKey)?;
        let payload_digest = Sha256::digest(package.elf);
        if payload_digest.as_slice() != package.elf_sha256.as_slice() {
            return Err(SignatureError::PayloadHash);
        }
        let signature = Signature::from_slice(package.signature)
            .map_err(|_| SignatureError::SignatureEncoding)?;
        if signature.normalize_s().is_some() {
            return Err(SignatureError::NonCanonicalSignature);
        }
        let verifying_key = VerifyingKey::from_sec1_bytes(key.sec1_public_key)
            .map_err(|_| SignatureError::PublicKey)?;
        verifying_key
            .verify(package.signed_header_manifest(), &signature)
            .map_err(|_| SignatureError::InvalidSignature)
    }
}
