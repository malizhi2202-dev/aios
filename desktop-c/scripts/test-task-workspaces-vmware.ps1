param(
    [string]$Vmrun = 'D:\soft\vm\vmrun.exe',
    [int]$TimeoutSeconds = 45
)
$ErrorActionPreference = 'Stop'
$stageRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$dist = Join-Path $stageRoot 'dist'
$efiSource = Join-Path $stageRoot 'target/x86_64-unknown-uefi/release/aios-boot.efi'
$rootSource = Join-Path $dist 'AIOSROOT.BIN'
foreach ($file in @($Vmrun,$efiSource,$rootSource)) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Required file missing: $file" }
}

function Get-RunningVmList {
    $output = & $Vmrun -T ws list
    if ($LASTEXITCODE -ne 0) { throw "vmrun list failed: $Vmrun" }
    @($output | ForEach-Object { $_.Trim() } | Where-Object { $_ -match '(?i)\.vmx$' } | Sort-Object -Unique)
}
function Get-FileSha([string]$Path) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash }

$baseline = @(Get-RunningVmList)
$runDir = Join-Path $dist ('task6-vmware-' + [Guid]::NewGuid().ToString('N').Substring(0,12))
New-Item -ItemType Directory -Path $runDir | Out-Null
$vmx = Join-Path $runDir 'AIOS-M31-TASK-WORKSPACES.vmx'
$serial = Join-Path $runDir 'task-vmware-serial.log'
$flatService = Join-Path $runDir 'service-flat.vmdk'
$serviceVmdk = Join-Path $runDir 'service.vmdk'
$bootVmdk = Join-Path $runDir 'boot.vmdk'
$started = $false

try {
    $efi = Join-Path $runDir 'aios-boot.efi'
    $root = Join-Path $runDir 'AIOSROOT.BIN'
    Copy-Item -LiteralPath $efiSource -Destination $efi
    Copy-Item -LiteralPath $rootSource -Destination $root
    & (Join-Path $PSScriptRoot 'build-task-vmware-bootdisk.ps1') -BootVmdk $bootVmdk -EfiFile $efi -RootFile $root |
        Set-Content -LiteralPath (Join-Path $runDir 'bootdisk-build.log')

    $serviceBytes = [byte[]]::new(4MB)
    $tag = [Text.Encoding]::ASCII.GetBytes('AIOS-FSC4-DISPOSABLE-20261128')
    [Array]::Copy($tag, 0, $serviceBytes, 63 * 512, $tag.Length)
    [IO.File]::WriteAllBytes($flatService, $serviceBytes)
    $serviceBaseline = [IO.File]::ReadAllBytes($flatService)
    $descriptor = @'
# Disk DescriptorFile
version=1
CID=48def111
parentCID=ffffffff
createType="monolithicFlat"
RW 8192 FLAT "service-flat.vmdk" 0
ddb.adapterType = "ide"
ddb.geometry.cylinders = "8"
ddb.geometry.heads = "16"
ddb.geometry.sectors = "63"
'@
    [IO.File]::WriteAllText($serviceVmdk, $descriptor + [Environment]::NewLine, [Text.Encoding]::ASCII)
    $serviceInitialHash = Get-FileSha $flatService
    $bootFlat = Join-Path $runDir 'boot-flat.vmdk'
    $bootInitialHash = Get-FileSha $bootFlat

    $vmxText = @'
.encoding = "UTF-8"
config.version = "8"
virtualHW.version = "16"
displayName = "AIOS M3.1 Task Workspaces"
guestOS = "other-64"
firmware = "efi"
uefi.secureBoot.enabled = "FALSE"
memsize = "256"
numvcpus = "1"
mks.enable3d = "FALSE"
scsi0.present = "TRUE"
scsi0.virtualDev = "lsilogic"
scsi0:0.present = "TRUE"
scsi0:0.fileName = "boot.vmdk"
scsi0:0.startConnected = "TRUE"
scsi0:0.redo = ""
ide0:0.present = "TRUE"
ide0:0.fileName = "service.vmdk"
ide0:0.deviceType = "disk"
ide0:0.startConnected = "TRUE"
ide0:0.redo = ""
serial0.present = "TRUE"
serial0.fileType = "file"
serial0.fileName = "task-vmware-serial.log"
serial0.startConnected = "TRUE"
ethernet0.present = "FALSE"
sound.present = "FALSE"
usb.present = "FALSE"
floppy0.present = "FALSE"
'@
    if ($vmxText -match '(?i)physicaldrive' -or $vmxText -match '(?im)^scsi\d+:\d+\.fileName\s*=\s*"(?!boot\.vmdk)' -or
        $vmxText -match '(?im)^ide\d+:\d+\.fileName\s*=\s*"(?!service\.vmdk)') { throw 'VMX contains an unexpected disk reference' }
    $uuidBytes = [Guid]::NewGuid().ToByteArray()
    $uuidPairs = @($uuidBytes | ForEach-Object { '{0:x2}' -f $_ })
    $uuid = '56 4d ' + ($uuidPairs[2..7] -join ' ') + '-' + ($uuidPairs[8..15] -join ' ')
    $extraVmx = @"
virtualHW.productCompatibility = "hosted"
vmxstats.filename = "AIOS-M31-TASK-WORKSPACES.scoreboard"
numa.autosize.cookie = "10012"
numa.autosize.vcpu.maxPerVirtualNode = "1"
uuid.bios = "$uuid"
uuid.location = "$uuid"
scsi0.pciSlotNumber = "16"
svga.vramSize = "268435456"
vmotion.checkpointFBSize = "134217728"
vmotion.checkpointSVGAPrimarySize = "268435456"
monitor.phys_bits_used = "43"
cleanShutdown = "TRUE"
softPowerOff = "FALSE"
"@
    $vmxText += [Environment]::NewLine + $extraVmx
    [IO.File]::WriteAllText($vmx, $vmxText + [Environment]::NewLine, [Text.Encoding]::ASCII)

    $out = Join-Path $runDir 'vmrun.stdout.log'
    $err = Join-Path $runDir 'vmrun.stderr.log'
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $proc = Start-Process -FilePath $Vmrun -ArgumentList @('-T','ws','start',('"' + $vmx + '"'),'nogui') `
        -WorkingDirectory $runDir -WindowStyle Hidden -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
    $started = $true
    $guestText = ''
    $seenRunning = $false
    while ($timer.Elapsed.TotalSeconds -lt $TimeoutSeconds) {
        $active = @(Get-RunningVmList)
        if ($active | Where-Object { $_ -ieq $vmx }) {
            $seenRunning = $true
        } elseif ($seenRunning) {
            break
        }
        Start-Sleep -Milliseconds 250
    }
    $startExitCode = if ($proc.HasExited) { $proc.ExitCode } else { 'still-running' }

    # VMware holds the serial file exclusively while the VM is powered on.
    # Stop only this new test VM before reading its complete captured log.
    $running = @(Get-RunningVmList)
    if ($running | Where-Object { $_ -ieq $vmx }) {
        & $Vmrun -T ws stop $vmx hard | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Could not stop this fresh VM before serial review: $vmx" }
    }
    $started = $false
    if (Test-Path -LiteralPath $serial -PathType Leaf) {
        $guestText = [IO.File]::ReadAllText($serial)
    }
    if (-not $guestText.Contains('AIOS TASK WORKFLOW PASS')) {
        if ($guestText) { [IO.File]::WriteAllText((Join-Path $runDir 'incomplete-serial.log'), $guestText) }
        $startText = @((Get-Content -LiteralPath $out -ErrorAction SilentlyContinue) + (Get-Content -LiteralPath $err -ErrorAction SilentlyContinue)) -join [Environment]::NewLine
        throw "Guest did not complete Task A/B within the $TimeoutSeconds-second end-to-end timeout (vmrunExit=$startExitCode): $startText. Evidence: $runDir"
    }

    $expected = @(
        'AIOS EFI ENTRY',
        'AIOS BOOT ROOT VERIFIED',
        'AIOS PACKAGE INSTALL PASS count=2',
        'AIOS TASK PROVIDER task=1 workspace=11 app=org.example.alpha capability=alpha.echo.v1',
        'AIOS TASK BROWSER OPEN task=1 workspace=11 session=1',
        'AIOS TASK BROWSER OPEN task=1 workspace=11 session=2',
        'AIOS TASK BROWSER COOKIE task=1 workspace=11 session=1 result=0',
        'AIOS TRAP STACK PASS capacity=65536 guard=4096 peak=',
        'AIOS TASK WEB CAPTURE task=1 workspace=11 session=1 page=',
        'AIOS TASK SUBMIT task=2 workspace=22 parent=1',
        'AIOS TASK PROVIDER task=2 workspace=22 app=org.example.alpha capability=alpha.echo.v1',
        'AIOS TASK BROWSER OPEN task=2 workspace=22 session=1',
        'AIOS TASK BROWSER COOKIE task=2 workspace=22 session=1 result=0',
        'AIOS TASK WEB DENIED task=2 workspace=22 session=2 result=-13',
        'AIOS TASK WEB CAPTURE task=2 workspace=22 session=1 page=',
        'AIOS TASK STATUS task=1 target=2 status=0',
        'AIOS TASK BROWSER CLEANUP task=2 workspace=22 remaining=0',
        'AIOS TASK STATUS task=1 target=2 status=2',
        'AIOS TASK BROWSER CLEANUP task=1 workspace=11 remaining=0',
        'AIOS TASK WORKFLOW PASS completed=2 pool=32'
    )
    $last = -1
    foreach ($marker in $expected) {
        $index = $guestText.IndexOf($marker, [StringComparison]::Ordinal)
        if ($index -le $last) { throw "Missing or out-of-order guest marker [$marker]. Evidence: $runDir" }
        $last = $index
    }
    $stackLines = [regex]::Matches($guestText, '(?m)^AIOS TRAP STACK PASS capacity=(\d+) guard=(\d+) peak=(\d+)\r?$')
    if ($stackLines.Count -ne 2) { throw "Expected two measured trap-stack captures, found $($stackLines.Count). Evidence: $runDir" }
    foreach ($match in $stackLines) {
        $capacity = [int]$match.Groups[1].Value
        $guard = [int]$match.Groups[2].Value
        $peak = [int]$match.Groups[3].Value
        if ($capacity -ne 65536 -or $guard -ne 4096 -or $peak -ge ($capacity * 3 / 4)) {
            throw "Trap-stack measurement is outside the 64 KiB budget with 25% headroom (capacity=$capacity guard=$guard peak=$peak). Evidence: $runDir"
        }
    }
    foreach ($marker in @(
        'AIOS TASK FILE task=1 workspace=11 op=18 result=1',
        'AIOS TASK FILE task=1 workspace=11 op=18 result=2',
        'AIOS TASK FILE task=2 workspace=22 op=18 result=1',
        'AIOS TASK FILE task=2 workspace=22 op=18 result=2',
        'AIOS TASK FILE task=1 workspace=11 op=19 result=19',
        'AIOS TASK FILE task=1 workspace=11 op=19 result=55',
        'AIOS TASK FILE task=2 workspace=22 op=19 result=18',
        'AIOS TASK FILE task=2 workspace=22 op=19 result=54')) {
        if (-not $guestText.Contains($marker)) { throw "Missing private file result [$marker]. Evidence: $runDir" }
    }
    if ([regex]::Matches($guestText,'AIOS TASK FILE task=1 workspace=11 op=19 result=19').Count -ne 3 -or
        [regex]::Matches($guestText,'AIOS TASK FILE task=1 workspace=11 op=19 result=55').Count -ne 3) {
        throw 'Task A did not read back both private outputs before and after Task B'
    }
    if ($guestText -notmatch 'AIOS TASK WEB CAPTURE task=1 workspace=11 session=1 page=\d+ csv=19 document=55' -or
        $guestText -notmatch 'AIOS TASK WEB CAPTURE task=2 workspace=22 session=1 page=\d+ csv=18 document=54') {
        throw 'Task A/B did not produce their workspace-specific CSV and Markdown artifacts'
    }
    $alphaCalls = [regex]::Matches($guestText,'AIOS PACKAGE INVOKE PASS app=org\.example\.alpha capability=alpha\.echo\.v1 bytes=6').Count
    $workspaceAProviderCalls = [regex]::Matches($guestText,'AIOS TASK PROVIDER task=1 workspace=11 app=org\.example\.alpha').Count
    $workspaceBProviderCalls = [regex]::Matches($guestText,'AIOS TASK PROVIDER task=2 workspace=22 app=org\.example\.alpha').Count
    if ($alphaCalls -ne 3 -or $workspaceAProviderCalls -ne 2 -or $workspaceBProviderCalls -ne 1) {
        throw "Expected shared alpha provider calls A=2/B=1, observed alpha=$alphaCalls A=$workspaceAProviderCalls B=$workspaceBProviderCalls"
    }
    if ($guestText -match 'AIOS SELFTEST FAIL|AIOS TASK FILE .*result=-|AIOS PACKAGE INVOKE DENIED') { throw 'Guest reported a failed or denied Task A/B operation' }
    [IO.File]::WriteAllText((Join-Path $runDir 'task-serial.log'), $guestText)

    $running = @(Get-RunningVmList)
    if ($running | Where-Object { $_ -ieq $vmx }) {
        & $Vmrun -T ws stop $vmx hard | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Could not stop this fresh VM: $vmx" }
    }
    $started = $false

    $serviceFinal = [IO.File]::ReadAllBytes($flatService)
    if ($serviceFinal.Length -ne $serviceBaseline.Length) { throw 'Service VMDK extent size changed' }
    $outsideChanged = 0
    $fileNonzero = 0
    $packageNonzero = 0
    for ($sector = 0; $sector -lt 8192; $sector++) {
        $allowed = ($sector -ge 64 -and $sector -lt 132) -or ($sector -ge 256 -and $sector -lt 2304)
        $changed = $false
        for ($byte = 0; $byte -lt 512; $byte++) {
            $offset = $sector * 512 + $byte
            if ($serviceFinal[$offset] -ne $serviceBaseline[$offset]) { $changed = $true }
            if ($sector -ge 64 -and $sector -lt 132 -and $serviceFinal[$offset] -ne 0) { $fileNonzero++ }
            if ($sector -ge 256 -and $sector -lt 2304 -and $serviceFinal[$offset] -ne 0) { $packageNonzero++ }
        }
        if ($changed -and -not $allowed) { $outsideChanged++ }
    }
    if ($outsideChanged -ne 0 -or $fileNonzero -eq 0 -or $packageNonzero -eq 0) {
        throw "Service disk audit failed: outsideChanged=$outsideChanged fileBytes=$fileNonzero packageBytes=$packageNonzero"
    }
    $bootFinalHash = Get-FileSha $bootFlat
    if ($bootFinalHash -ne $bootInitialHash) { throw 'Read-only boot disk changed during guest run' }
    if ((Get-FileSha $flatService) -eq $serviceInitialHash) { throw 'Service disk remained unchanged despite guest writes' }
    $after = @(Get-RunningVmList)
    if ((@($baseline) -join "`n") -cne (@($after) -join "`n")) { throw 'VMware running-VM inventory did not return to its baseline' }

    [IO.File]::WriteAllText((Join-Path $runDir 'task6-vmware-result.txt'), @(
        'PASS: new VMware EFI/SCSI boot guest completed ring3 Task A/B workflow.',
        "boot disk sha256 $bootInitialHash (unchanged)",
        "service disk initial sha256 $serviceInitialHash",
        "service disk final sha256 $(Get-FileSha $flatService)",
        "nonzero file-region bytes $fileNonzero; nonzero package-region bytes $packageNonzero; changed sectors outside authorized ranges $outsideChanged",
        'VMware inventory restored to baseline.'
    ) -join [Environment]::NewLine, [Text.Encoding]::ASCII)
    Get-Content -LiteralPath (Join-Path $runDir 'task6-vmware-result.txt')
    Get-Content -LiteralPath (Join-Path $runDir 'task-serial.log') | Where-Object { $_ -match '^AIOS (TASK|PACKAGE|FILE)' }
}
finally {
    if ($started) {
        $active = @(Get-RunningVmList)
        if ($active | Where-Object { $_ -ieq $vmx }) {
            & $Vmrun -T ws stop $vmx hard | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "Could not stop this fresh VM during cleanup: $vmx" }
        }
        $afterCleanup = @(Get-RunningVmList)
        if ((@($baseline) -join "`n") -cne (@($afterCleanup) -join "`n")) { throw "VMware inventory changed. Evidence: $runDir" }
    }
}
