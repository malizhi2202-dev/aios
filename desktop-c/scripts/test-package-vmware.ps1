param(
    [string]$Vmrun = 'D:\soft\vm\vmrun.exe',
    [int]$TimeoutSeconds = 90
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dist = Join-Path $root 'dist'
$sourceIso = Join-Path $dist 'aios-x86_64.iso'
$sums = Join-Path $dist 'SHA256SUMS'
$alpha = Join-Path $dist 'org.example.alpha.aiospkg'
$beta = Join-Path $dist 'org.example.beta.aiospkg'
$keyIdPath = Join-Path $root 'tests\fixtures\test-key-id.hex'
$privateKeyPath = Join-Path $root 'tests\fixtures\test-signing-key.hex'
foreach ($path in @($Vmrun,$sourceIso,$sums,$alpha,$beta,$keyIdPath,$privateKeyPath)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Required file not found: $path" }
}
$expectedIso = ((Get-Content -LiteralPath $sums -TotalCount 1) -split '\s+')[0].ToUpperInvariant()
$isoHash = (Get-FileHash -LiteralPath $sourceIso -Algorithm SHA256).Hash
if ($expectedIso -notmatch '^[0-9A-F]{64}$' -or $isoHash -ne $expectedIso) { throw 'ISO checksum mismatch.' }
$privateText = (Get-Content -LiteralPath $privateKeyPath -Raw).Trim()
if ([Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($sourceIso)).Contains($privateText)) { throw 'Private signing key text is present in the ISO.' }

function Get-RunningVmList {
    $output = & $Vmrun -T ws list
    if ($LASTEXITCODE -ne 0) { throw "vmrun list failed: $Vmrun" }
    @($output | ForEach-Object { $_.Trim() } | Where-Object { $_ -match '(?i)\.vmx$' } | Sort-Object -Unique)
}

function Assert-BaselineInventory([string[]]$Baseline, [string]$Phase) {
    $current = @(Get-RunningVmList)
    $before = @($Baseline | Sort-Object -Unique) -join "`n"
    $after = @($current | Sort-Object -Unique) -join "`n"
    if ($before -cne $after) { throw "VMware inventory changed after $Phase. Expected [$before], found [$after]. Evidence: $runDir" }
}

function Assert-SafeGeneratedVmx([string]$Text, [string]$Path) {
    if ($Text -match '(?i)physicaldrive') { throw 'Generated VMX references a physical drive.' }
    $diskMatches = [regex]::Matches($Text,'(?im)^(?:ide\d+:\d+|scsi\d+:\d+)\.fileName\s*=\s*"([^"]+)"\s*$')
    if ($diskMatches.Count -ne 2) { throw "Expected exactly one test disk and one ISO, found $($diskMatches.Count) disk-file declarations." }
    if ($Text -notmatch '(?im)^ide0:0\.fileName\s*=\s*"package\.vmdk"\s*$' -or
        $Text -notmatch '(?im)^ide1:0\.fileName\s*=\s*"aios-x86_64\.iso"\s*$' -or
        $Text -notmatch '(?im)^ide1:0\.deviceType\s*=\s*"cdrom-image"\s*$') {
        throw 'Generated VMX does not bind only the dedicated package VMDK and the verified ISO.'
    }
    if ($Text -match '(?im)^scsi\d+\.present\s*=\s*"TRUE"') { throw 'Generated VMX unexpectedly enables a SCSI controller.' }
    if (-not (Test-Path -LiteralPath (Join-Path (Split-Path -Parent $Path) 'package.vmdk') -PathType Leaf)) { throw 'Dedicated VMDK descriptor is missing.' }
}

function Write-ZeroDisk([string]$Path) {
    $stream = [IO.File]::Open($Path,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
    try { $stream.SetLength(4194304); $stream.Flush($true) } finally { $stream.Dispose() }
}

function Get-FileSha([string]$Path) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash }

function Audit-PackageFlat([string]$Path, [string]$Phase) {
    $bytes = [IO.File]::ReadAllBytes($Path)
    if ($bytes.Length -ne 4194304) { throw "${Phase}: package VMDK extent changed size." }
    $allowedStart = 256 * 512
    $allowedEnd = 2304 * 512
    $outsideNonzero = 0
    $insideNonzero = 0
    for ($index = 0; $index -lt $bytes.Length; $index++) {
        if ($index -ge $allowedStart -and $index -lt $allowedEnd) {
            if ($bytes[$index] -ne 0) { $insideNonzero++ }
        } elseif ($bytes[$index] -ne 0) { $outsideNonzero++ }
    }
    if ($outsideNonzero -ne 0 -or $insideNonzero -eq 0) { throw "${Phase}: VMDK writes escaped LBA 256..2303 or no package data was committed." }
    @{ sha256 = Get-FileSha $Path; nonzeroBytesInAllowedRange = $insideNonzero; outsideRangeNonzeroBytes = $outsideNonzero }
}

$runDir = Join-Path $dist ('package-vmware-' + [Guid]::NewGuid().ToString('N').Substring(0,12))
New-Item -ItemType Directory -Path $runDir | Out-Null
$baseline = @(Get-RunningVmList)
$baselineText = @($baseline) -join "`n"
Copy-Item -LiteralPath $sourceIso -Destination (Join-Path $runDir 'aios-x86_64.iso')
$flat = Join-Path $runDir 'package-flat.vmdk'
Write-ZeroDisk $flat
$flatInitialHash = Get-FileSha $flat
$descriptor = @'
# Disk DescriptorFile
version=1
CID=48def111
parentCID=ffffffff
createType="monolithicFlat"
RW 8192 FLAT "package-flat.vmdk" 0
ddb.adapterType = "ide"
ddb.geometry.cylinders = "8"
ddb.geometry.heads = "16"
ddb.geometry.sectors = "63"
'@
$vmdk = Join-Path $runDir 'package.vmdk'
[IO.File]::WriteAllText($vmdk,$descriptor+[Environment]::NewLine,[Text.Encoding]::ASCII)
$vmx = Join-Path $runDir 'M23-PACKAGE-SDK.vmx'
$vmxText = @'
.encoding = "UTF-8"
config.version = "8"
virtualHW.version = "16"
displayName = "AIOS M2.3 Package Acceptance"
guestOS = "other-64"
firmware = "efi"
uefi.secureBoot.enabled = "FALSE"
memsize = "128"
numvcpus = "1"
mks.enable3d = "FALSE"
ide0:0.present = "TRUE"
ide0:0.fileName = "package.vmdk"
ide0:0.deviceType = "disk"
ide0:0.startConnected = "TRUE"
ide1:0.present = "TRUE"
ide1:0.deviceType = "cdrom-image"
ide1:0.fileName = "aios-x86_64.iso"
ide1:0.startConnected = "TRUE"
bios.bootOrder = "cdrom"
serial0.present = "TRUE"
serial0.fileType = "file"
serial0.fileName = "vmware-serial.log"
serial0.startConnected = "TRUE"
ethernet0.present = "FALSE"
sound.present = "FALSE"
usb.present = "FALSE"
floppy0.present = "FALSE"
'@
Assert-SafeGeneratedVmx $vmxText $vmx
[IO.File]::WriteAllText($vmx,$vmxText+[Environment]::NewLine,[Text.Encoding]::ASCII)

function Assert-Guest([string]$Text, [string]$Inventory, [string]$Phase) {
    $markers = @(
        $Inventory,
        'AIOS PACKAGE INSTALL PASS count=2',
        'AIOS PACKAGE INVOKE PASS app=org.example.alpha capability=alpha.echo.v1 bytes=6',
        'AIOS PACKAGE INVOKE PASS app=org.example.beta capability=beta.echo.v1 bytes=16',
        'AIOS PACKAGE INVOKE DENIED caller=8 result=-13',
        'AIOS PACKAGE REVOKE app=org.example.alpha',
        'AIOS PACKAGE INVOKE DENIED caller=7 result=-2',
        'AIOS INIT CYCLES OK normal=96 fault=32 total=128 pool=32'
    )
    if ($Text -match 'AIOS SELFTEST FAIL') { throw "${Phase}: guest self-test failed. Evidence: $runDir" }
    $last = -1
    foreach ($marker in $markers) {
        $index = $Text.IndexOf($marker,[StringComparison]::Ordinal)
        if ($index -le $last) { throw "${Phase}: missing or out-of-order guest marker [$marker]. Evidence: $runDir" }
        $last = $index
    }
}

function Boot-Phase([string]$Phase, [string]$Inventory) {
    $serial = Join-Path $runDir 'vmware-serial.log'
    $out = Join-Path $runDir "$Phase-vmrun.stdout.log"
    $err = Join-Path $runDir "$Phase-vmrun.stderr.log"
    if (Test-Path -LiteralPath $serial) { throw 'Stale VMware serial log exists before boot.' }
    $proc = Start-Process -FilePath $Vmrun -ArgumentList @('-T','ws','start',('"'+$vmx+'"'),'nogui') -WorkingDirectory $runDir -WindowStyle Hidden -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
    $startExited = $proc.WaitForExit(45000)
    $startExitCode = if ($startExited) { $proc.ExitCode } else { 'still-running' }
    $text = ''
    try {
        $watch = [Diagnostics.Stopwatch]::StartNew()
        while ($watch.Elapsed.TotalSeconds -lt $TimeoutSeconds) {
            $active = @(Get-RunningVmList)
            if (-not ($active | Where-Object { $_ -ieq $vmx })) { break }
            Start-Sleep -Milliseconds 250
        }
        $active = @(Get-RunningVmList)
        if ($active | Where-Object { $_ -ieq $vmx }) {
            & $Vmrun -T ws stop $vmx hard | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "${Phase}: timeout cleanup could not stop the exact test VM." }
        }
        if (Test-Path -LiteralPath $serial) { $text = [IO.File]::ReadAllText($serial) }
        if (-not $text.Contains('AIOS INIT CYCLES OK') -and -not $text.Contains('AIOS SELFTEST FAIL')) {
            throw "${Phase}: guest did not report a terminal marker (vmrunExit=$startExitCode). Evidence: $runDir"
        }
        Assert-Guest $text $Inventory $Phase
    } finally {
        $active = @(Get-RunningVmList)
        if ($active | Where-Object { $_ -ieq $vmx }) {
            & $Vmrun -T ws stop $vmx hard | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "${Phase}: could not stop the exact test VM." }
        }
        if (Test-Path -LiteralPath $serial) {
            Move-Item -LiteralPath $serial -Destination (Join-Path $runDir "$Phase-serial.log")
        }
        Assert-BaselineInventory $baseline $Phase
    }
    $logPath = Join-Path $runDir "$Phase-serial.log"
    @{ phase=$Phase; serial=$logPath; serialSha256=(Get-FileSha $logPath); guestMarkers=($text -split '\r?\n' | Where-Object { $_ -match '^AIOS PACKAGE|^AIOS INIT CYCLES' }) }
}

try {
    $boot1 = Boot-Phase 'boot-1' 'AIOS PACKAGE STORE INVENTORY generation=0 count=0'
    $disk1 = Audit-PackageFlat $flat 'boot-1'
    $boot2 = Boot-Phase 'boot-2' 'AIOS PACKAGE STORE INVENTORY generation=3 count=1'
    $disk2 = Audit-PackageFlat $flat 'boot-2'
    if ($flatInitialHash -eq $disk1.sha256) { throw 'First guest boot did not change the dedicated package VMDK.' }
    if ($disk1.sha256 -eq $disk2.sha256) { throw 'Second cold boot did not commit the package update/uninstall cycle.' }
    Assert-BaselineInventory $baseline 'final cleanup'
    $result = [ordered]@{
        result = 'PASS'
        vmrun = $Vmrun
        baselineRunningVms = $baseline
        runningVmsAfterCleanup = @(Get-RunningVmList)
        isoSha256 = $isoHash
        alphaPackageSha256 = (Get-FileSha $alpha)
        betaPackageSha256 = (Get-FileSha $beta)
        keyId = (Get-Content -LiteralPath $keyIdPath -Raw).Trim()
        vmdkDescriptorSha256 = (Get-FileSha $vmdk)
        initialFlatSha256 = $flatInitialHash
        boot1FlatAudit = $disk1
        boot2FlatAudit = $disk2
        boots = @($boot1,$boot2)
        vmxSha256 = (Get-FileSha $vmx)
        harnessSha256 = (Get-FileSha $PSCommandPath)
        dedicatedDisk = $true
        physicalDrive = $false
        baselineInventoryRestored = $true
    }
    $resultPath = Join-Path $runDir 'acceptance.json'
    $result | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $resultPath -Encoding utf8
    "AIOS PACKAGE VMWARE ACCEPTANCE PASS: $resultPath"
} catch {
    $_ | Out-String | Set-Content -LiteralPath (Join-Path $runDir 'failure.log') -Encoding utf8
    throw
} finally {
    $current = @(Get-RunningVmList)
    if ($current | Where-Object { $_ -ieq $vmx }) {
        & $Vmrun -T ws stop $vmx hard | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Final cleanup could not stop $vmx" }
    }
    Assert-BaselineInventory $baseline 'final cleanup'
}
