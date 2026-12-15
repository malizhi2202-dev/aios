param([string]$Vmrun = 'D:\soft\vm\vmrun.exe', [int]$TimeoutSeconds = 45, [switch]$Unmarked)
$ErrorActionPreference = 'Stop'
$dist = Join-Path (Split-Path -Parent $PSScriptRoot) 'dist'
$dist = Join-Path $dist 'fs-c2'
$sourceIso = Join-Path $dist 'aios-x86_64.iso'
$sourceVmx = Join-Path $PSScriptRoot 'AIOS-M21.vmx'
$expectedHash = ((Get-Content -LiteralPath (Join-Path $dist 'SHA256SUMS') -TotalCount 1) -split '\s+')[0]
if ($expectedHash -notmatch '^[0-9a-f]{64}$' -or (Get-FileHash -LiteralPath $sourceIso -Algorithm SHA256).Hash -ne $expectedHash) {
    throw 'AIOS ISO checksum mismatch.'
}
$cfg = Get-Content -LiteralPath $sourceVmx -Raw
if ($cfg -match '(?im)\.vmdk|\.physicalDrive|scsi\d+\.present\s*=\s*"TRUE"|ethernet\d+\.present\s*=\s*"TRUE"' -or
    $cfg -notmatch '(?m)^ide1:0\.deviceType = "cdrom-image"\s*$') {
    throw 'Unexpected VMX. Only a CD-only VM without a network adapter is accepted.'
}
$runDir = Join-Path $dist ('vmware-test-' + [Guid]::NewGuid().ToString('N').Substring(0,12))
New-Item -ItemType Directory -Path $runDir | Out-Null
Copy-Item -LiteralPath $sourceIso,$sourceVmx -Destination $runDir
$vmx = Join-Path $runDir 'AIOS-M21.vmx'
$flat = $null
if ($true) {
    $flat = Join-Path $runDir 'fixture-flat.vmdk'
    $disk = [byte[]]::new(4194304)
    [Array]::Fill[byte]($disk, 0xa5)
    [Array]::Clear($disk, 29*512, 3*512)
    if (!$Unmarked) {
        $tag=[Text.Encoding]::ASCII.GetBytes('AIOS-FSC2-DISPOSABLE-20261128')
        [Array]::Copy($tag,0,$disk,29*512,$tag.Length)
    }
    [Array]::Fill[byte]($disk, 0x12, 17*512, 512)
    [Array]::Fill[byte]($disk, 0x34, 20*512, 512)
    [IO.File]::WriteAllBytes($flat,$disk)
    $diskHash=(Get-FileHash -LiteralPath $flat).Hash
    $descriptor=@'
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
    $ide=@'
ide0:0.present = "TRUE"
ide0:0.fileName = "fixture.vmdk"
ide0:0.deviceType = "disk"
'@
    [IO.File]::AppendAllText($vmx,[Environment]::NewLine+$ide+[Environment]::NewLine,[Text.Encoding]::ASCII)
}
function Boot([string]$phase, [string]$expect) {
$serial = Join-Path $runDir 'vmware-serial.log'
$out = Join-Path $runDir 'vmrun-out.log'
$err = Join-Path $runDir 'vmrun-err.log'
$proc = Start-Process -FilePath $Vmrun -ArgumentList @('-T','ws','start',('"' + $vmx + '"'),'nogui') -WorkingDirectory $runDir -WindowStyle Hidden -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
if (-not $proc.WaitForExit(45000)) { throw "vmrun start timed out. Logs: $runDir" }
if ($proc.ExitCode -ne 0) {
    Get-Content -LiteralPath $out,$err
    throw "vmrun start failed ($($proc.ExitCode)). Logs: $runDir"
}
try {
    $logText = ''
    $timer = [Diagnostics.Stopwatch]::StartNew()
    while ($timer.Elapsed.TotalSeconds -lt $TimeoutSeconds) {
        if (Test-Path -LiteralPath $serial) {
            $logText = Get-Content -LiteralPath $serial -Raw
            if ($logText -match 'AIOS (INIT CYCLES OK|SELFTEST FAIL)') { break }
        }
        Start-Sleep -Milliseconds 250
    }
    if ($logText -notmatch 'AIOS ELF USER DATA BSS OK' -or $logText -match 'AIOS SELFTEST FAIL') { throw "Missing or failed guest log: $serial" }
    if ($logText -notmatch 'AIOS ATA READ PASS sectors=8192 window=17\+4 bounds=3') { throw "ATA verified read missing: $serial" }
    if (!$logText.Contains($expect) -or $logText.Contains('AIOS JOURNAL NO ACK')) { throw "Expected $expect in $serial" }
    if ($phase -ne 'commit' -and $logText.Contains('AIOS JOURNAL DURABLE')) { throw "Unexpected write in $phase" }
    $markers = @('AIOS EFI ENTRY','AIOS BOOT ROOT VERIFIED','AIOS EXIT_BOOT_SERVICES OK','AIOS ELF TRUNCATED REJECTED','AIOS ELF PLAN OK','AIOS ELF PAGE POLICY OK','AIOS LIFE POOL OOM ATOMIC','AIOS KERNEL TABLES OK','AIOS RING3 OK','AIOS TIMER SWITCH','AIOS USER IO DENIED','AIOS USER TEXT WRITE DENIED','AIOS USER DATA EXEC DENIED','AIOS HW PF CONTAINED','AIOS LIFE RECYCLE OK','AIOS IPC AND PRIVATE MEMORY OK','AIOS M1 PASS','AIOS M2.1 PASS','AIOS INIT CYCLES OK normal=96 fault=32 total=128 pool=32')
    $last = -1
    foreach ($mark in $markers) {
        $index = $logText.IndexOf($mark,[StringComparison]::Ordinal)
        if ($index -le $last) { throw "Missing or misordered marker $mark. Log: $serial" }
        $last = $index
    }
    "PASS: $serial"
    $logText -split '\r?\n' | Where-Object { $_ -match '^AIOS ' }
} finally {
    # Stop only this invocation's fresh VM and its optional generated test disk.
    & $Vmrun -T ws stop $vmx hard | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Could not power off test VM: $vmx" }
}

    Copy-Item -LiteralPath $serial -Destination (Join-Path $runDir "$phase-serial.log")
}
function RegionHash([byte[]]$bytes, [int]$offset, [int]$length) {
    $sha=[Security.Cryptography.SHA256]::Create()
    try { [BitConverter]::ToString($sha.ComputeHash($bytes,$offset,$length)) }
    finally { $sha.Dispose() }
}
if ($Unmarked) {
    Boot 'unmarked' 'AIOS JOURNAL MARKER REJECTED'
    if ((Get-FileHash -LiteralPath $flat).Hash -ne $diskHash) { throw 'Unmarked test disk changed' }
    "PASS unmarked disk unchanged: $runDir"
} else {
    Boot 'commit' 'AIOS JOURNAL DURABLE seq=1 bounds=3'
    $written=[IO.File]::ReadAllBytes($flat)
    if ($written.Length -ne $disk.Length) { throw 'Wrong extent length' }
    $begin=30*512
    $end=31*512
    if ((RegionHash $written 0 $begin) -ne (RegionHash $disk 0 $begin) -or
        (RegionHash $written $end ($disk.Length-$end)) -ne (RegionHash $disk $end ($disk.Length-$end)) -or
        (RegionHash $written $begin 512) -eq (RegionHash $disk $begin 512)) { throw 'Unexpected changed sectors' }
    $committed=(Get-FileHash -LiteralPath $flat).Hash
    Boot 'restart' 'AIOS JOURNAL RESTART RECOVERED seq=1 bounds=3'
    if ((Get-FileHash -LiteralPath $flat).Hash -ne $committed) { throw 'Restart unexpectedly wrote to fixture' }
    "PASS only LBA 30 changed; restart recovered without writing: $runDir"
}
