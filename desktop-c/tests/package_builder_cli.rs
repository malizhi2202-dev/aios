#![cfg(feature = "host-package-builder")]

use aios::package_format::PackageView;
use aios::package_signature::TrustStore;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let unique = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("aios-package-builder-{}-{unique}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn cli_builds_and_signs_a_package_from_host_inputs() {
    let temp = TempDir::new();
    let manifest = temp.0.join("echo.manifest");
    let elf = temp.0.join("echo.elf");
    let key_id = temp.0.join("key-id.hex");
    let output = temp.0.join("echo.aiospkg");
    fs::write(
        &manifest,
        "app_id=org.example.cli\nversion=1.0.0\nabi_min=1\nabi_max=1\ncapability=echo.v1|text.v1|1|text.v1|1|device.log|1\n",
    )
    .unwrap();
    fs::write(&elf, b"ring3 provider from the CLI fixture").unwrap();
    fs::write(&key_id, "746573742d6b65792d69642d30303031\n").unwrap();
    let key = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/test-signing-key.hex");

    let result = Command::new(env!("CARGO_BIN_EXE_package-builder"))
        .arg(&manifest)
        .arg(&elf)
        .arg(&key)
        .arg(&key_id)
        .arg(&output)
        .output()
        .unwrap();
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));

    let package_bytes = fs::read(&output).unwrap();
    let package = PackageView::parse(&package_bytes).unwrap();
    assert_eq!(package.app_id, "org.example.cli");
    assert_eq!(package.elf, b"ring3 provider from the CLI fixture");
    assert_eq!(TrustStore::test_store().verify(&package), Ok(()));
}
