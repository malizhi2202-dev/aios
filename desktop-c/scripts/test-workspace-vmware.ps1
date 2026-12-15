param([string]$Vmrun = 'D:\soft\vm\vmrun.exe', [int]$TimeoutSeconds = 45, [switch]$Unmarked)
$ErrorActionPreference = 'Stop'
$dist = Join-Path (Split-Path -Parent $PSScriptRoot) 'dist'
$dist = Join-Path $dist 'fs-c3b2'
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
    [Array]::Clear($disk, 39*512, 5*512)
    if (!$Unmarked) {
        $tag=[Text.Encoding]::ASCII.GetBytes('AIOS-FSC3B-DISPOSABLE-20261128')
        [Array]::Copy($tag,0,$disk,39*512,$tag.Length)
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
    if (!$logText.Contains($expect)) { throw "Expected $expect in $serial" }
    if ($phase -ne 'unmarked') {
        $cases=@(@(0,0,11,22,49),@(1,1,22,11,114),@(1,2,22,11,114),@(0,3,11,22,49))
        foreach($case in $cases) {
            $slot,$instance,$owner,$peer,$value=$case
            $prefix="AIOS WORKSPACE CALL slot=$slot instance=$instance owner=$owner requested="
            $marks=@("${prefix}$peer op=11 result=-1","${prefix}$peer op=12 result=-1","${prefix}$owner op=11 result=$value")
            foreach($mark in $marks) {
                if(!$logText.Contains($mark)){throw "Missing $mark in $serial"}
            }
        }
        $count=[regex]::Matches($logText,' op=12 result=1\r?\n').Count
        $wanted=if($phase -eq 'commit'){2}else{0}
        if($count -ne $wanted){throw "Unexpected successful write count in $phase"}
        $marks=@('AIOS WORKSPACE B HELD','AIOS WORKSPACE A EXITED generation=0',
            'AIOS WORKSPACE A RELAUNCHED generation=1',
            'AIOS WORKSPACE CALL slot=0 instance=2 owner=11 requested=11 op=11 result=49',
            'AIOS WORKSPACE A RECOVERED B ALIVE',
            'AIOS WORKSPACE CALL slot=1 instance=2 owner=22 requested=22 op=11 result=114')
        $last=-1
        foreach($mark in $marks) {
            $index=$logText.IndexOf($mark,[StringComparison]::Ordinal)
            if($index -le $last){throw "Missing or misordered A relaunch marker $mark"}
            $last=$index
        }
        foreach($op in @(11,12)) {
            $mark="AIOS WORKSPACE CALL slot=0 instance=2 owner=11 requested=22 op=$op result=-1"
            if(!$logText.Contains($mark)){throw "Missing $mark in $serial"}
        }
    } elseif ($logText.Contains('AIOS WORKSPACE CALL')) {throw 'Unmarked device was exposed'}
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

    Move-Item -LiteralPath $serial -Destination (Join-Path $runDir "$phase-serial.log")
}
function RegionHash([byte[]]$bytes, [int]$offset, [int]$length) {
    $sha=[Security.Cryptography.SHA256]::Create()
    try { [BitConverter]::ToString($sha.ComputeHash($bytes,$offset,$length)) }
    finally { $sha.Dispose() }
}
if ($Unmarked) {
    Boot 'unmarked' 'AIOS WORKSPACE DEVICE CLOSED'
    if ((Get-FileHash -LiteralPath $flat).Hash -ne $diskHash) { throw 'Unmarked test disk changed' }
    "PASS unmarked disk unchanged: $runDir"
} else {
    Boot 'commit' 'AIOS WORKSPACE DEVICE READY'
    $written=[IO.File]::ReadAllBytes($flat)
    if ($written.Length -ne $disk.Length) { throw 'Wrong extent length' }
    $a=40*512
    $b=42*512
    if ((RegionHash $written 0 $a) -ne (RegionHash $disk 0 $a) -or
        (RegionHash $written ($a+512) 512) -ne (RegionHash $disk ($a+512) 512) -or
        (RegionHash $written ($b+512) ($disk.Length-$b-512)) -ne (RegionHash $disk ($b+512) ($disk.Length-$b-512)) -or
        (RegionHash $written $a 512) -eq (RegionHash $disk $a 512) -or
        (RegionHash $written $b 512) -eq (RegionHash $disk $b 512)) { throw 'Unexpected changed sectors' }
    $committed=(Get-FileHash -LiteralPath $flat).Hash
    Boot 'restart' 'AIOS WORKSPACE DEVICE READY'
    if ((Get-FileHash -LiteralPath $flat).Hash -ne $committed) { throw 'Restart unexpectedly wrote to fixture' }
    "PASS A relaunched while B stayed alive; only LBA 40 and 42 changed; restart recovered without writing: $runDir"
}
