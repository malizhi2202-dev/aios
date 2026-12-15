param(
    [string]$Vmrun = 'D:\soft\vm\vmrun.exe',
    [int]$TimeoutSeconds = 45,
    [switch]$Unmarked,
    [switch]$NoDisk
)
$ErrorActionPreference = 'Stop'
$dist = Join-Path (Split-Path -Parent $PSScriptRoot) 'dist\fs-c4'
$sourceIso = Join-Path $dist 'aios-x86_64.iso'
$sourceVmx = Join-Path $PSScriptRoot 'AIOS-M21.vmx'
$expectedHash = ((Get-Content -LiteralPath (Join-Path $dist 'SHA256SUMS') -TotalCount 1) -split '\s+')[0]
if ($expectedHash -notmatch '^[0-9a-f]{64}$' -or (Get-FileHash -LiteralPath $sourceIso -Algorithm SHA256).Hash -ne $expectedHash) {
    throw 'AIOS ISO checksum mismatch'
}
$cfg = Get-Content -LiteralPath $sourceVmx -Raw
if ($cfg -match '(?im)\.vmdk|\.physicalDrive|scsi\d+\.present\s*=\s*"TRUE"|ethernet\d+\.present\s*=\s*"TRUE"' -or
    $cfg -notmatch '(?m)^ide1:0\.deviceType = "cdrom-image"\s*$') {
    throw 'Expected a CD-only template without physical disks or network adapters'
}
$runDir = Join-Path $dist ('vmware-test-' + [Guid]::NewGuid().ToString('N').Substring(0,12))
New-Item -ItemType Directory -Path $runDir | Out-Null
Copy-Item -LiteralPath $sourceIso,$sourceVmx -Destination $runDir
$vmx = Join-Path $runDir 'AIOS-M21.vmx'
$flat = $null
$baseline = $null
if (!$NoDisk) {
    $flat = Join-Path $runDir 'fixture-flat.vmdk'
    $disk = [byte[]]::new(4194304)
    [Array]::Fill[byte]($disk, 0xa5)
    [Array]::Clear($disk, 63*512, 69*512)
    if (!$Unmarked) {
        $tag = [Text.Encoding]::ASCII.GetBytes('AIOS-FSC4-DISPOSABLE-20261128')
        [Array]::Copy($tag, 0, $disk, 63*512, $tag.Length)
    }
    [Array]::Fill[byte]($disk, 0x12, 17*512, 512)
    [Array]::Fill[byte]($disk, 0x34, 20*512, 512)
    [IO.File]::WriteAllBytes($flat, $disk)
    $baseline = (Get-FileHash -LiteralPath $flat -Algorithm SHA256).Hash
    $descriptor = @'
# Disk DescriptorFile
version=1
CID=48def111
parentCID=ffffffff
createType="monolithicFlat"
RW 8192 FLAT "fixture-flat.vmdk" 0
ddb.adapterType = "ide"
ddb.geometry.cylinders = "8"
ddb.geometry.heads = "16"
ddb.geometry.sectors = "63"
'@
    [IO.File]::WriteAllText((Join-Path $runDir 'fixture.vmdk'),$descriptor+[Environment]::NewLine,[Text.Encoding]::ASCII)
    $ide = @'
ide0:0.present = "TRUE"
ide0:0.fileName = "fixture.vmdk"
ide0:0.deviceType = "disk"
'@
    [IO.File]::AppendAllText($vmx,[Environment]::NewLine+$ide+[Environment]::NewLine,[Text.Encoding]::ASCII)
}
function RegionHash([byte[]]$bytes,[int]$offset,[int]$length) {
    $sha = [Security.Cryptography.SHA256]::Create()
    try { [BitConverter]::ToString($sha.ComputeHash($bytes,$offset,$length)) }
    finally { $sha.Dispose() }
}
function Boot([string]$phase,[string]$expect) {
    $serial = Join-Path $runDir 'vmware-serial.log'
    $out = Join-Path $runDir 'vmrun-out.log'
    $err = Join-Path $runDir 'vmrun-err.log'
    $proc = Start-Process -FilePath $Vmrun -ArgumentList @('-T','ws','start',('"'+$vmx+'"'),'nogui') -WorkingDirectory $runDir -WindowStyle Hidden -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
    if (-not $proc.WaitForExit(45000) -or $proc.ExitCode -ne 0) { throw "vmrun start failed; evidence: $runDir" }
    try {
        $log = ''
        $timer = [Diagnostics.Stopwatch]::StartNew()
        while ($timer.Elapsed.TotalSeconds -lt $TimeoutSeconds) {
            if (Test-Path -LiteralPath $serial) {
                $log = Get-Content -LiteralPath $serial -Raw
                if ($log -match 'AIOS (INIT CYCLES OK|SELFTEST FAIL)') { break }
            }
            Start-Sleep -Milliseconds 250
        }
        if ($log -notmatch 'AIOS INIT CYCLES OK normal=96 fault=32 total=128 pool=32' -or
            $log -match 'AIOS SELFTEST FAIL' -or !$log.Contains($expect)) {
            throw "Guest acceptance failed in $phase; serial: $serial"
        }
        foreach($mark in @('AIOS EFI ENTRY','AIOS EXIT_BOOT_SERVICES OK','AIOS M1 PASS','AIOS M2.1 PASS','AIOS WORKSPACE A RELAUNCHED generation=1')) {
            if (!$log.Contains($mark)) { throw "Missing $mark in $serial" }
        }
        if (!$NoDisk -and !$log.Contains('AIOS ATA READ PASS sectors=8192 window=17+4 bounds=3')) {
            throw "ATA read regression missing in $serial"
        }
        if (!$NoDisk -and !$Unmarked) {
            foreach($case in @(@(0,0,11,22),@(1,1,22,11),@(1,2,22,11),@(0,3,11,22))) {
                $slot,$instance,$owner,$peer = $case
                $prefix = "AIOS FILE CALL slot=$slot instance=$instance owner=$owner requested="
                foreach($mark in @("${prefix}$peer op=19 result=-1","${prefix}$owner op=19 result=512","${prefix}$owner op=19 result=88","${prefix}$owner op=20 result=1")) {
                    if (!$log.Contains($mark)) { throw "Missing $mark in $serial" }
                }
            }
            $wanted = if ($phase -eq 'commit') { 2 } else { 0 }
            foreach($code in @(1,2)) {
                if ([regex]::Matches($log," op=18 result=$code`r?`n").Count -ne $wanted) {
                    throw "Unexpected file write count in $phase"
                }
            }
        }
        "PASS $phase serial: $serial"
    } finally {
        & $Vmrun -T ws stop $vmx hard | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Could not stop exact test VM: $vmx" }
        if (Test-Path -LiteralPath $serial) { Move-Item -LiteralPath $serial -Destination (Join-Path $runDir "$phase-serial.log") }
    }
}
if ($NoDisk) {
    Boot 'nodisk' 'AIOS FILE DEVICE CLOSED'
    "PASS C4 no disk: $runDir"
} elseif ($Unmarked) {
    Boot 'unmarked' 'AIOS FILE DEVICE CLOSED'
    if ((Get-FileHash -LiteralPath $flat -Algorithm SHA256).Hash -ne $baseline) { throw 'Unmarked disk changed' }
    "PASS C4 unmarked unchanged: $runDir"
} else {
    Boot 'commit' 'AIOS FILE DEVICE READY'
    $written = [IO.File]::ReadAllBytes($flat)
    if ((RegionHash $written 0 (64*512)) -ne (RegionHash $disk 0 (64*512)) -or
        (RegionHash $written (132*512) ($disk.Length-132*512)) -ne (RegionHash $disk (132*512) ($disk.Length-132*512)) -or
        (RegionHash $written (64*512) (68*512)) -eq (RegionHash $disk (64*512) (68*512))) {
        throw 'Unexpected changed sectors in C4 fixture'
    }
    $committed = (Get-FileHash -LiteralPath $flat -Algorithm SHA256).Hash
    Boot 'restart' 'AIOS FILE DEVICE READY'
    if ((Get-FileHash -LiteralPath $flat -Algorithm SHA256).Hash -ne $committed) { throw 'Restart wrote to C4 fixture' }
    "PASS C4 A relaunched with B alive; cold restart readback; only LBA 64..131 writable: $runDir"
}
