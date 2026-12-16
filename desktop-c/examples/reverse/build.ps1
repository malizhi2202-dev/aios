#requires -Version 7
# Build a test provider without changing the desktop bundle, catalog or guest.
[CmdletBinding()]
param([string]$Rustc = 'rustc')
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$savedAsm = $env:AIOS_USER_ASM
Push-Location $root
try {
    $sysroot = & $Rustc --print sysroot
    $hostTriple = ((& $Rustc -vV) -match '^host: ')[0].Substring(6)
    $lld = Join-Path $sysroot "lib/rustlib/$hostTriple/bin/rust-lld.exe"
    if (!(Test-Path $lld)) { throw 'Expected rust-lld.exe in this Windows Rust toolchain' }
    $dest = (New-Item -ItemType Directory -Force -Path 'target/reverse-demo').FullName
    $env:AIOS_USER_ASM = (Resolve-Path 'user/app-alpha.S').Path.Replace('\','/')
    & $Rustc --crate-name reverse_provider --crate-type lib --target x86_64-unknown-none --emit=obj scripts/assemble-user.rs -o "$dest/reverse.o"
    if ($LASTEXITCODE) { throw 'Cannot assemble provider. Check x86_64-unknown-none.' }
    & $lld -flavor gnu -m elf_x86_64 -z max-page-size=0x1000 -T user/link.ld -o "$dest/reverse.elf" "$dest/reverse.o"
    if ($LASTEXITCODE) { throw 'ELF link failed' }
    $package = "$dest/org.example.reverse.aiospkg"
    & cargo run --locked --features host-package-builder --bin package-builder -- `
        examples/reverse/reverse.manifest "$dest/reverse.elf" `
        tests/fixtures/test-signing-key.hex tests/fixtures/test-key-id.hex $package
    if ($LASTEXITCODE) { throw 'Package build failed' }
    & cargo run --locked --example reverse -- $package
    if ($LASTEXITCODE) { throw 'Package or tool check failed' }
    Write-Output $package
} finally {
    $env:AIOS_USER_ASM = $savedAsm
    Pop-Location
}
