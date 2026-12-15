$ErrorActionPreference = 'Stop'
$stageRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$repoRoot = (Resolve-Path (Join-Path $stageRoot '..')).Path
Set-Location $stageRoot

if (-not $env:CARGO_HOME) { $env:CARGO_HOME = Join-Path $repoRoot '.toolchain/cargo' }
if (-not $env:RUSTUP_HOME) { $env:RUSTUP_HOME = Join-Path $repoRoot '.toolchain/rustup' }
if (-not $env:RUSTUP_TOOLCHAIN) { $env:RUSTUP_TOOLCHAIN = 'stable-x86_64-pc-windows-gnu' }
$env:PATH = (Join-Path $env:CARGO_HOME 'bin') + ';' + $env:PATH
$rustc = Join-Path $env:CARGO_HOME 'bin/rustc.exe'
if (-not (Test-Path -LiteralPath $rustc)) { throw "rustc shim not found: $rustc" }
$rustOutput = & $rustc --print sysroot
if ($LASTEXITCODE -ne 0) { throw 'rustc could not report its sysroot' }
$rustHost = (& $rustc -vV | Where-Object { $_ -like 'host:*' } | Select-Object -First 1).Substring(5).Trim()
$lld = Join-Path $rustOutput "lib/rustlib/$rustHost/bin/rust-lld.exe"
if (-not (Test-Path -LiteralPath $lld)) { throw "rust-lld not found: $lld" }

New-Item -ItemType Directory -Force -Path (Join-Path $stageRoot 'dist') | Out-Null
$inspector = Join-Path $stageRoot 'dist/inspect-user-elf.exe'
& $rustc --edition=2021 (Join-Path $stageRoot 'scripts/inspect-user-elf.rs') -o $inspector
if ($LASTEXITCODE -ne 0) { throw 'failed to compile ELF inspector' }

$features = ",$($env:AIOS_FEATURES),"
$definitions = [System.Collections.Generic.List[string]]::new()
if ($features.Contains(',ata-workspace-test,') -or $features.Contains(',workspace-fault-test,')) { $definitions.Add('WORKSPACE_TEST') }
if ($features.Contains(',workspace-fault-test,')) { $definitions.Add('WORKSPACE_FAULT_TEST') }
if ($features.Contains(',file-workspace-test,') -or $features.Contains(',file-fault-test,') -or $features.Contains(',task-workspace-test,')) { $definitions.Add('FILE_WORKSPACE_TEST') }
if ($features.Contains(',file-fault-test,')) { $definitions.Add('FILE_FAULT_TEST') }
if ($features.Contains(',package-store-test,') -or $features.Contains(',task-workspace-test,')) { $definitions.Add('PACKAGE_STORE_TEST') }
if ($features.Contains(',task-workspace-test,')) { $definitions.Add('TASK_WORKSPACE_TEST') }
$childDefinitions = @($definitions.ToArray())
if ($features.Contains(',m33-workbench,')) { $childDefinitions += 'M33_WORKBENCH' }

function Build-UserElf([string]$Name, [string]$Source, [string[]]$Symbols) {
    $asmInput = Join-Path $stageRoot "dist/.$Name-llvm.s"
    $lines = [System.Collections.Generic.List[string]]::new()
    foreach ($symbol in $Symbols) { $lines.Add(".set $symbol, 1") }
    $lines.Add(".include `"$Source`"")
    [IO.File]::WriteAllLines($asmInput, $lines, [Text.UTF8Encoding]::new($false))

    $env:AIOS_USER_ASM = $asmInput.Replace('\', '/')
    $objectPath = Join-Path $stageRoot "dist/$Name.o"
    & $rustc --crate-name ($Name.Replace('-', '_')) --crate-type lib --target x86_64-unknown-none --emit=obj `
        (Join-Path $stageRoot 'scripts/assemble-user.rs') -o $objectPath
    if ($LASTEXITCODE -ne 0) { throw "LLVM assembly failed for $Source" }

    $elfPath = Join-Path $stageRoot "dist/$Name.elf"
    & $lld -flavor gnu -m elf_x86_64 -z max-page-size=0x1000 -T (Join-Path $stageRoot 'user/link.ld') -o $elfPath $objectPath
    if ($LASTEXITCODE -ne 0) { throw "ELF link failed for $Source" }

    $layout = & $inspector $elfPath
    if ($LASTEXITCODE -ne 0) { throw "ELF validation failed for $elfPath" }
    [IO.File]::WriteAllLines((Join-Path $stageRoot "dist/$Name-layout.log"), $layout, [Text.UTF8Encoding]::new($false))
}

Build-UserElf 'user-check' 'user/check.S' @()
if ($features.Contains(',m33-workbench,')) {
    if ($env:AIOS_M33_AUDIO_SMOKE -eq '1') {
        Build-UserElf 'user-audio-smoke' 'user/audio-smoke.S' @()
        Copy-Item -LiteralPath (Join-Path $stageRoot 'dist/user-audio-smoke.elf') -Destination (Join-Path $stageRoot 'dist/user-init.elf') -Force
        Copy-Item -LiteralPath (Join-Path $stageRoot 'dist/user-audio-smoke-layout.log') -Destination (Join-Path $stageRoot 'dist/user-init-layout.log') -Force
    } elseif ($env:AIOS_M33_INTERACTIVE -eq '1') {
        $objectPath = Join-Path $stageRoot 'dist/user-workbench.o'
        $elfPath = Join-Path $stageRoot 'dist/user-workbench.elf'
        $voiceFixtureCfg = if ($env:AIOS_M33_VOICE_FIXTURE_TEST -eq '1') { @('--cfg','m33_voice_fixture_test') } else { @() }
        $maxPages=160
        $extraObjects=@()
        if ($features.Contains(',guest-qwen,')) {
            $maxPages=216
            $voiceFixtureCfg+=@('--cfg','guest_qwen')
            if ($env:AIOS_QWEN_SMOKE -eq '1') { $voiceFixtureCfg+=@('--cfg','qwen_smoke') }
            $qwenObj=Join-Path $stageRoot 'dist/qwen.o'
            $qwenFeatures = if ($env:AIOS_GUEST_SSE2_ONLY -eq '1') { '+sse,+sse2,-soft-float' } else { '+sse,+sse2,+avx,+avx2,+fma,-soft-float' }
            & $rustc --edition 2024 --crate-type lib --crate-name aios_qwen --target x86_64-unknown-none -C panic=abort -C opt-level=3 -C codegen-units=1 -C target-feature=$qwenFeatures -C code-model=large -C relocation-model=static --emit=obj user/qwen/mod.rs -o $qwenObj
            if ($LASTEXITCODE) {throw 'Qwen CPU object build failed'}
            $extraObjects+=@($qwenObj)
        }
        & $rustc @voiceFixtureCfg --edition=2024 --crate-type bin --target x86_64-unknown-none --emit=obj `
            -C panic=abort -C relocation-model=static -C code-model=large -C opt-level=z `
            -o $objectPath (Join-Path $stageRoot 'user/workbench.rs')
        if ($LASTEXITCODE -ne 0) { throw 'Ring-3 Workbench object build failed' }

        $userLib = Join-Path $rustOutput 'lib/rustlib/x86_64-unknown-none/lib'
        $coreLib = Get-ChildItem -LiteralPath $userLib -Filter 'libcore-*.rlib' | Select-Object -First 1
        $builtinsLib = Get-ChildItem -LiteralPath $userLib -Filter 'libcompiler_builtins-*.rlib' | Select-Object -First 1
        if (-not $coreLib -or -not $builtinsLib) { throw 'Rust x86_64-unknown-none core libraries are missing' }
        $linkArgs = @(
            '-flavor','gnu','--gc-sections','--strip-all','-z','max-page-size=0x1000',
            '-T',(Join-Path $stageRoot 'user/link.ld'),'-L',$userLib,$objectPath
            $extraObjects
            '-o',$elfPath,
            '--start-group',$coreLib.FullName,$builtinsLib.FullName,'--end-group'
        )
        & $lld @linkArgs
        if ($LASTEXITCODE -ne 0) { throw 'Ring-3 Workbench link failed' }
        $layout = & $inspector $elfPath
        if ($LASTEXITCODE -ne 0) { throw 'Ring-3 Workbench ELF validation failed' }
        # Match elf_process_inner: four page tables, four stack pages, then the two LOAD segments.
        $pages = if ($features.Contains(',guest-qwen,')) {15} else {8}
        $segments = 0
        foreach ($line in $layout) {
            if ($line -match 'LOAD .*memsz=0x([0-9a-f]+)') {
                $pages += [Math]::Ceiling([Convert]::ToInt32($Matches[1],16) / 4096)
                $segments++
            }
        }
        if ($segments -ne 2 -or $pages -gt $maxPages) { throw "Invalid workbench ELF layout ($segments segments, $pages pages)" }
        Write-Host "Workbench uses $pages of $maxPages pages"

        [IO.File]::WriteAllLines((Join-Path $stageRoot 'dist/user-workbench-layout.log'), $layout, [Text.UTF8Encoding]::new($false))
        Copy-Item -LiteralPath $elfPath -Destination (Join-Path $stageRoot 'dist/user-init.elf') -Force
        Copy-Item -LiteralPath (Join-Path $stageRoot 'dist/user-workbench-layout.log') -Destination (Join-Path $stageRoot 'dist/user-init-layout.log') -Force
    } elseif ($env:AIOS_M33_INPUT_SMOKE -eq '1') {
        Build-UserElf 'user-input-smoke' 'user/input-smoke.S' @()
        Copy-Item -LiteralPath (Join-Path $stageRoot 'dist/user-input-smoke.elf') -Destination (Join-Path $stageRoot 'dist/user-init.elf') -Force
        Copy-Item -LiteralPath (Join-Path $stageRoot 'dist/user-input-smoke-layout.log') -Destination (Join-Path $stageRoot 'dist/user-init-layout.log') -Force
    } else {
        $displaySymbols = @($definitions.ToArray())
        if ($env:AIOS_M33_DISPLAY_HOLD -eq '1') { $displaySymbols = @('M33_DISPLAY_HOLD') }
        Build-UserElf 'user-display-smoke' 'user/display-smoke.S' $displaySymbols
        Copy-Item -LiteralPath (Join-Path $stageRoot 'dist/user-display-smoke.elf') -Destination (Join-Path $stageRoot 'dist/user-init.elf') -Force
        Copy-Item -LiteralPath (Join-Path $stageRoot 'dist/user-display-smoke-layout.log') -Destination (Join-Path $stageRoot 'dist/user-init-layout.log') -Force
    }
} else {
    Build-UserElf 'user-init' 'user/init.S' $definitions.ToArray()
}
Build-UserElf 'user-child' 'user/child.S' $childDefinitions
Build-UserElf 'package-alpha' 'user/app-alpha.S' @()
Build-UserElf 'package-beta' 'user/app-beta.S' @()

Write-Output "Built and validated user ELFs for AIOS_FEATURES=$($env:AIOS_FEATURES)"
