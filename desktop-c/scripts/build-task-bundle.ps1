[CmdletBinding()]
param([switch]$M33Workbench,[switch]$DisplayHold,[switch]$M33Input,[switch]$M33Interactive,[switch]$M33AudioSmoke,[switch]$M33VoiceFixture)

$ErrorActionPreference = 'Stop'
if ($DisplayHold -and -not $M33Workbench) { throw '-DisplayHold requires -M33Workbench.' }
if ($M33Input -and -not $M33Workbench) { throw '-M33Input requires -M33Workbench.' }
if ($M33Interactive -and -not $M33Workbench) { throw '-M33Interactive requires -M33Workbench.' }
if ($M33AudioSmoke -and -not $M33Workbench) { throw '-M33AudioSmoke requires -M33Workbench.' }
if ($M33VoiceFixture -and -not $M33Interactive) { throw '-M33VoiceFixture requires -M33Interactive.' }
if (@([bool]$M33Input,[bool]$DisplayHold,[bool]$M33Interactive,[bool]$M33AudioSmoke).Where({$_}).Count -gt 1) {
    throw '-M33Input, -DisplayHold, -M33Interactive, and -M33AudioSmoke are mutually exclusive.'
}
$stageRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$repoRoot = (Resolve-Path (Join-Path $stageRoot '..')).Path
Push-Location $stageRoot
try {
    if (-not $env:CARGO_HOME) { $env:CARGO_HOME = Join-Path $repoRoot '.toolchain/cargo' }
    if (-not $env:RUSTUP_HOME) { $env:RUSTUP_HOME = Join-Path $repoRoot '.toolchain/rustup' }
    if (-not $env:RUSTUP_TOOLCHAIN) { $env:RUSTUP_TOOLCHAIN = 'stable-x86_64-pc-windows-gnu' }
    $env:PATH = (Join-Path $env:CARGO_HOME 'bin') + ';' + $env:PATH
    if ($M33Workbench) { $env:AIOS_FEATURES = 'task-workspace-test,m33-workbench' }
    else { $env:AIOS_FEATURES = 'task-workspace-test' }
    if ($M33Interactive) {
        $env:AIOS_M33_INTERACTIVE = '1'
        if ($env:AIOS_GUEST_QWEN -eq '1') { $env:AIOS_FEATURES += ',guest-qwen' }
    }
    else { Remove-Item Env:AIOS_M33_INTERACTIVE -ErrorAction SilentlyContinue }
    if ($DisplayHold) { $env:AIOS_M33_DISPLAY_HOLD = '1' }
    else { Remove-Item Env:AIOS_M33_DISPLAY_HOLD -ErrorAction SilentlyContinue }
    if ($M33Input) { $env:AIOS_FEATURES += ',m33-input-diagnostic'; $env:AIOS_M33_INPUT_SMOKE = '1' }
    else { Remove-Item Env:AIOS_M33_INPUT_SMOKE -ErrorAction SilentlyContinue }
    if ($M33AudioSmoke) { $env:AIOS_M33_AUDIO_SMOKE = '1' }
    else { Remove-Item Env:AIOS_M33_AUDIO_SMOKE -ErrorAction SilentlyContinue }
    if ($M33VoiceFixture) { $env:AIOS_M33_VOICE_FIXTURE_TEST = '1' }
    else { Remove-Item Env:AIOS_M33_VOICE_FIXTURE_TEST -ErrorAction SilentlyContinue }
    & (Join-Path $stageRoot 'scripts/build-user-rust.ps1')
    if ($LASTEXITCODE -ne 0) { throw 'User ELF build failed' }
    Copy-Item -LiteralPath dist/user-init.elf -Destination dist/task-user-init.elf -Force
    Copy-Item -LiteralPath dist/user-child.elf -Destination dist/task-user-child.elf -Force

    $cargo = Join-Path $env:CARGO_HOME 'bin/cargo.exe'
    foreach ($app in @('alpha','beta')) {
        & $cargo run --offline --locked --quiet --features host-package-builder --bin package-builder -- `
            "tests/fixtures/$app.manifest" "dist/package-$app.elf" `
            tests/fixtures/test-signing-key.hex tests/fixtures/test-key-id.hex `
            "dist/org.example.$app.aiospkg"
        if ($LASTEXITCODE -ne 0) { throw "Package build failed for $app" }
    }

    function Get-Crc32([byte[]]$Bytes) {
        [long]$value = 4294967295
        foreach ($byte in $Bytes) {
            $value = $value -bxor [long]$byte
            for ($bit = 0; $bit -lt 8; $bit++) {
                if (($value -band 1) -ne 0) { $value = ($value -shr 1) -bxor 3988292384L }
                else { $value = $value -shr 1 }
            }
        }
        return [uint32]($value -bxor 4294967295L)
    }

    $packages = [System.Collections.Generic.List[byte[]]]::new()
    $packages.Add([IO.File]::ReadAllBytes((Join-Path $stageRoot 'dist/org.example.alpha.aiospkg')))
    $packages.Add([IO.File]::ReadAllBytes((Join-Path $stageRoot 'dist/org.example.beta.aiospkg')))
    $catalogStream = [IO.MemoryStream]::new()
    $catalogWriter = [IO.BinaryWriter]::new($catalogStream)
    $catalogWriter.Write([Text.Encoding]::ASCII.GetBytes('AIOSCAT1'))
    $catalogWriter.Write([byte]$packages.Count)
    $catalogWriter.Write([byte[]]::new(7))
    foreach ($package in $packages) {
        if ($package.Length -eq 0) { throw 'Empty signed package in catalog' }
        $catalogWriter.Write([uint32]$package.Length)
        $catalogWriter.Write((Get-Crc32 $package))
        $catalogWriter.Write($package)
    }
    $catalogWriter.Flush()
    [IO.File]::WriteAllBytes((Join-Path $stageRoot 'dist/package-catalog.bin'), $catalogStream.ToArray())
    $catalogWriter.Dispose()
    $catalogStream.Dispose()

    $parts = [System.Collections.Generic.List[byte[]]]::new()
    $parts.Add([IO.File]::ReadAllBytes((Join-Path $stageRoot 'dist/user-check.elf')))
    $parts.Add([IO.File]::ReadAllBytes((Join-Path $stageRoot 'dist/task-user-init.elf')))
    $parts.Add([IO.File]::ReadAllBytes((Join-Path $stageRoot 'dist/task-user-child.elf')))
    $parts.Add([IO.File]::ReadAllBytes((Join-Path $stageRoot 'dist/package-catalog.bin')))
    $rootStream = [IO.MemoryStream]::new()
    $rootWriter = [IO.BinaryWriter]::new($rootStream)
    $rootWriter.Write([Text.Encoding]::ASCII.GetBytes('AIOSRB02'))
    foreach ($part in $parts) {
        if ($part.Length -eq 0) { throw 'Empty boot bundle member' }
        $rootWriter.Write([uint32]$part.Length)
        $rootWriter.Write((Get-Crc32 $part))
    }
    foreach ($part in $parts) { $rootWriter.Write($part) }
    $rootWriter.Flush()
    $rootBytes = $rootStream.ToArray()
    if ($rootBytes.Length -gt 1024KB) { throw 'Boot root exceeds firmware buffer' }
    [IO.File]::WriteAllBytes((Join-Path $stageRoot 'dist/AIOSROOT.BIN'), $rootBytes)
    $rootWriter.Dispose()
    $rootStream.Dispose()

    & $cargo run --offline --locked --quiet --features host-package-builder --bin verify-boot-bundle -- dist/AIOSROOT.BIN
    if ($LASTEXITCODE -ne 0) { throw 'Boot bundle validation failed' }

    Get-FileHash dist/task-user-init.elf,dist/task-user-child.elf,dist/package-catalog.bin,dist/AIOSROOT.BIN,dist/org.example.alpha.aiospkg,dist/org.example.beta.aiospkg -Algorithm SHA256 |
        ForEach-Object { '{0} {1}' -f $_.Hash, (Split-Path $_.Path -Leaf) } |
        Set-Content -LiteralPath dist/task6-artifacts.sha256
    Get-Content dist/task6-artifacts.sha256
}
finally { Pop-Location }
