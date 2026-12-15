use std::{env, fs, process};

fn run() -> Result<(), String> {
    let path = env::args().nth(1).ok_or_else(|| "usage: verify-boot-bundle FILE".to_owned())?;
    let bytes = fs::read(&path).map_err(|error| format!("{path}: {error}"))?;
    let parts = aios::boot_bundle::unpack(&bytes).map_err(|error| format!("root bundle: {error:?}"))?;
    aios::elf::Image::parse(parts[0]).map_err(|error| format!("user check ELF: {error:?}"))?;
    aios::elf::Image::parse(parts[1]).map_err(|error| format!("user init ELF: {error:?}"))?;
    aios::elf::Image::parse(parts[2]).map_err(|error| format!("user child ELF: {error:?}"))?;
    let catalog = aios::package_catalog::PackageCatalog::parse(parts[3])
        .map_err(|error| format!("package catalog: {error:?}"))?;
    println!("AIOS TASK BUNDLE PASS bytes={} apps={}", bytes.len(), catalog.len());
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("verify-boot-bundle: {error}");
        process::exit(2);
    }
}
