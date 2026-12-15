param([string]$Vmrun = 'D:\soft\vm\vmrun.exe', [int]$TimeoutSeconds = 60, [switch]$Gui, [switch]$M33Input, [switch]$DesktopBoot,[switch]$Qwen,[switch]$QwenSmoke)
$ErrorActionPreference = 'Stop'
if ($M33Input -and -not $Gui) { throw '-M33Input requires -Gui so a user can enter a guest key.' }
$stageRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$dist = Join-Path $stageRoot 'dist'
$efiSource = Join-Path $stageRoot 'target/x86_64-unknown-uefi/release/aios-boot.efi'
$rootSource = Join-Path $dist 'AIOSROOT.BIN'
foreach ($path in @($Vmrun,$efiSource,$rootSource)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Required file missing: $path" }
}

function Get-RunningVmList {
    $output = & $Vmrun -T ws list
    if ($LASTEXITCODE -ne 0) { throw "vmrun list failed: $Vmrun" }
    @($output | ForEach-Object { $_.Trim() } | Where-Object { $_ -match '(?i)\.vmx$' } | Sort-Object -Unique)
}
function Get-FileSha([string]$Path) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash }
function Get-ChangedLbas([byte[]]$Before, [byte[]]$After) {
    if ($Before.Length -ne $After.Length -or ($Before.Length % 512) -ne 0) {
        throw 'Service disk size changed or is not sector aligned.'
    }
    $changed = [System.Collections.Generic.List[int]]::new()
    for ($lba = 0; $lba -lt [int]($Before.Length / 512); $lba++) {
        $same = $true
        $offset = $lba * 512
        for ($byteIndex = 0; $byteIndex -lt 512; $byteIndex++) {
            if ($Before[$offset + $byteIndex] -ne $After[$offset + $byteIndex]) {
                $same = $false
                break
            }
        }
        if (-not $same) { $changed.Add($lba) }
    }
    return $changed.ToArray()
}

$baseline = @(Get-RunningVmList)
$runDir = Join-Path $dist ('m33-vmware-' + [Guid]::NewGuid().ToString('N').Substring(0,12))
New-Item -ItemType Directory -Path $runDir | Out-Null
$vmName = if ($M33Input) { 'AIOS-M33-INPUT' } else { 'AIOS-M33-DISPLAY' }
$vmx = Join-Path $runDir ($vmName + '.vmx')
$efi = Join-Path $runDir 'aios-boot.efi'
$root = Join-Path $runDir 'AIOSROOT.BIN'
$bootVmdk = Join-Path $runDir 'boot.vmdk'
$bootFlat = Join-Path $runDir 'boot-flat.vmdk'
$serviceFlat = Join-Path $runDir 'service-flat.vmdk'
$serviceVmdk = Join-Path $runDir 'service.vmdk'
$serial = Join-Path $runDir 'm33-vmware-serial.log'
$capture = Join-Path $runDir 'm33-workbench.png'
$started = $false
$captureWarning = $null

try {
    if ($DesktopBoot) {
        if ($M33Input -or $Gui) { throw "DesktopBoot requires background mode" }
    } elseif ($M33Input) {
        & (Join-Path $PSScriptRoot 'build-task-bundle.ps1') -M33Workbench -M33Input |
            Set-Content -LiteralPath (Join-Path $runDir 'task-bundle-build.log')
    } else {
        & (Join-Path $PSScriptRoot 'build-task-bundle.ps1') -M33Workbench -DisplayHold |
            Set-Content -LiteralPath (Join-Path $runDir 'task-bundle-build.log')
    }
    Copy-Item -LiteralPath $efiSource -Destination $efi
    Copy-Item -LiteralPath $rootSource -Destination $root
    & (Join-Path $PSScriptRoot 'build-task-vmware-bootdisk.ps1') -BootVmdk $bootVmdk -EfiFile $efi -RootFile $root |
        Set-Content -LiteralPath (Join-Path $runDir 'bootdisk-build.log')
    $bootInitialHash = Get-FileSha $bootFlat

    $serviceBytes = [byte[]]::new(4MB)
    $tag = [Text.Encoding]::ASCII.GetBytes('AIOS-M32-AR5-DISPOSABLE-20261130')
    [Array]::Copy($tag,0,$serviceBytes,63 * 512,$tag.Length)
    [IO.File]::WriteAllBytes($serviceFlat,$serviceBytes)
    $serviceInitialHash = Get-FileSha $serviceFlat
    $serviceInitialBytes = [IO.File]::ReadAllBytes($serviceFlat)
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
    [IO.File]::WriteAllText($serviceVmdk,$descriptor + [Environment]::NewLine,[Text.Encoding]::ASCII)

    $vmxText = @'
.encoding = "UTF-8"
config.version = "8"
virtualHW.version = "16"
displayName = "AIOS M3.3 Workbench Display Gate"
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
serial0.fileName = "m33-vmware-serial.log"
serial0.startConnected = "TRUE"
ethernet0.present = "FALSE"
sound.present = "FALSE"
usb.present = "FALSE"
floppy0.present = "FALSE"
svga.vramSize = "268435456"
vmotion.checkpointFBSize = "134217728"
vmotion.checkpointSVGAPrimarySize = "268435456"
monitor.phys_bits_used = "43"
cleanShutdown = "TRUE"
softPowerOff = "FALSE"
'@
    if ($vmxText -match '(?i)physicaldrive' -or
        $vmxText -notmatch '(?im)^scsi0:0\.fileName\s*=\s*"boot\.vmdk"' -or
        $vmxText -notmatch '(?im)^ide0:0\.fileName\s*=\s*"service\.vmdk"') {
        throw 'Generated VMX does not bind only the disposable boot and service disks.'
    }
    $uuidBytes = [Guid]::NewGuid().ToByteArray()
    $uuidPairs = @($uuidBytes | ForEach-Object { '{0:x2}' -f $_ })
    $uuid = '56 4d ' + ($uuidPairs[2..7] -join ' ') + '-' + ($uuidPairs[8..15] -join ' ')
    $vmxText += [Environment]::NewLine
    $vmxText += @"
virtualHW.productCompatibility = "hosted"
vmxstats.filename = "$vmName.scoreboard"
numa.autosize.cookie = "10012"
numa.autosize.vcpu.maxPerVirtualNode = "1"
uuid.bios = "$uuid"
uuid.location = "$uuid"
uuid.action = "create"
scsi0.pciSlotNumber = "16"
"@
    if ($M33Input) {
        $vmxText = $vmxText.Replace('AIOS M3.3 Workbench Display Gate','AIOS M3.3 Workbench Input Gate')
    }
    if ($Qwen) {
        if (!$DesktopBoot) {throw 'Qwen requires a background desktop test'}
        $model=(Resolve-Path -LiteralPath (Join-Path $dist 'qwen-model/model.vmdk')).Path
        $vmxText=$vmxText.Replace('memsize = "256"','memsize = "3072"')
        $vmxText += [Environment]::NewLine + @"
scsi0:1.present = "TRUE"
scsi0:1.fileName = "$model"
scsi0:1.mode = "independent-nonpersistent"
"@
    }
    [IO.File]::WriteAllText($vmx,$vmxText + [Environment]::NewLine,[Text.Encoding]::ASCII)

    $stdout = Join-Path $runDir 'vmrun.stdout.log'
    $stderr = Join-Path $runDir 'vmrun.stderr.log'
    $startMode = if ($Gui) { 'gui' } else { 'nogui' }
    $proc = Start-Process -FilePath $Vmrun -ArgumentList @('-T','ws','start',('"' + $vmx + '"'),$startMode) `
        -WorkingDirectory $runDir -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    $started = $true
    Start-Sleep -Milliseconds 500
    if ($proc.HasExited -and $proc.ExitCode -ne 0) {
        $startText = @((Get-Content -LiteralPath $stdout -ErrorAction SilentlyContinue) + (Get-Content -LiteralPath $stderr -ErrorAction SilentlyContinue)) -join [Environment]::NewLine
        throw "vmrun start failed ($($proc.ExitCode)): $startText. Evidence: $runDir"
    }
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $seenRunning = $false
    while ($timer.Elapsed.TotalSeconds -lt $TimeoutSeconds) {
        $active = @(Get-RunningVmList)
        if ($active | Where-Object { $_ -ieq $vmx }) {
            $seenRunning = $true
            # VMware holds serial-file logging with an exclusive handle while the
            # guest is running. Keep the GUI available for keyboard input, then
            # inspect the serial evidence only after stopping the VM below.
            $minimumRunSeconds = if ($M33Input) { 100 } elseif ($Qwen) { 70 } else { 25 }
            if ($Qwen) {
                $minimumRunSeconds=$TimeoutSeconds - 1
                try {
                    $live=Get-Content -LiteralPath $serial -Raw -ErrorAction Stop
                    if ($live.Contains('AIOS SELFTEST FAIL') -or $live.Contains('AIOS QWEN stage=99') -or $live.Contains('AIOS M33 INPUT WAIT BLOCK slot=0 task=')) { $minimumRunSeconds=0 }
                } catch {}
            }
            if ($timer.Elapsed.TotalSeconds -ge $minimumRunSeconds) {
                $captureLog = Join-Path $runDir 'capture-screen.log'
                & $Vmrun -T ws captureScreen $vmx $capture *> $captureLog
                if ($LASTEXITCODE -ne 0) {
                    $captureMessage = Get-Content -LiteralPath $captureLog -Raw -ErrorAction SilentlyContinue
                    if ($captureMessage -match 'VixVM_LoginInGuest|anonymous guest operations|匿名客户机操作') {
                        $captureWarning = $captureMessage.Trim()
                    } else {
                        throw "vmrun captureScreen failed: $captureMessage Evidence: $runDir"
                    }
                }
                break
            }
        } elseif ($seenRunning) {
            break
        }
        Start-Sleep -Milliseconds 250
    }
    if (-not $seenRunning) { throw "Fresh VMware guest did not start within $TimeoutSeconds seconds. Evidence: $runDir" }
    if ($M33Input) {
        # The final serial checks below run after the guest has been stopped,
        # when VMware releases its exclusive log handle.
    }

    if (@(Get-RunningVmList) | Where-Object { $_ -ieq $vmx }) {
        & $Vmrun -T ws stop $vmx hard | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Could not stop this fresh VM: $vmx" }
    }
    $started = $false
    $guestText = if (Test-Path -LiteralPath $serial -PathType Leaf) { [IO.File]::ReadAllText($serial) } else { '' }
    $requiredMarkers = @(
        'AIOS M33 GOP READY',
        'AIOS AR5 DEVICE READY',
        $(if ($DesktopBoot) { 'AIOS M33 UI_DRAW PASS desktop frame' } else { 'AIOS M33 UI_DRAW PASS count=5' })
    )
    if ($DesktopBoot) {
        $requiredMarkers += @('AIOS PACKAGE INSTALL PASS count=2','AIOS DESKTOP MOUSE ready=true','AIOS M33 INPUT WAIT BLOCK slot=0 task=')
    } elseif ($M33Input) {
        $requiredMarkers += @('AIOS M33 INPUT IRQ READY vector=0x21','AIOS M33 INPUT WAIT BLOCK slot=0 task=','AIOS M33 INPUT WAIT WAKE slot=0 task=')
    } else {
        $requiredMarkers += @(
            'AIOS PACKAGE INSTALL PASS count=2',
            'AIOS M33 UI_SUBMIT_REQUEST PASS',
            'AIOS M33 UI_LIST_TASKS PASS owner=11 count=1',
            'AIOS M33 UI_READ_RESULT PASS'
        )
    }
    if ($Qwen) { $requiredMarkers += @('AIOS QWEN SHA256 PASS','AIOS QWEN MAP slot=0 weights=RO,NX') }
    if ($QwenSmoke) { $requiredMarkers += 'AIOS QWEN stage=9 count=1 value=1' }
    foreach ($marker in $requiredMarkers) {
        if (-not $guestText.Contains($marker)) { throw "Missing guest marker [$marker]. Evidence: $runDir" }
    }
    if ($M33Input) {
        $blocked = [regex]::Match($guestText,'AIOS M33 INPUT WAIT BLOCK slot=0 task=(\d+) workspace=(\d+)')
        $woken = [regex]::Match($guestText,'AIOS M33 INPUT WAIT WAKE slot=0 task=(\d+) workspace=(\d+) unicode=(\d+)')
        if (-not $blocked.Success -or -not $woken.Success -or $blocked.Groups[1].Value -ne $woken.Groups[1].Value -or
            $blocked.Groups[2].Value -ne $woken.Groups[2].Value -or $woken.Groups[3].Value -ne '97') {
            throw "VMware input event did not preserve the task/workspace identity and deliver ASCII 'a'. Evidence: $runDir"
        }
    }
    if ($guestText -match 'AIOS SELFTEST FAIL|AIOS M33 UI_DRAW DENIED|AIOS M33 UI_SUBMIT_REQUEST DENIED|AIOS AR5 FAIL') { throw "Guest reported failure. Evidence: $runDir" }
    $imageBytes = [byte[]]::new(0)
    if ($null -eq $captureWarning) {
        if (-not (Test-Path -LiteralPath $capture -PathType Leaf)) { throw "VMware screen capture is missing. Evidence: $runDir" }
        $imageBytes = [IO.File]::ReadAllBytes($capture)
        $pngSignature = [byte[]](137,80,78,71,13,10,26,10)
        for ($index = 0; $index -lt $pngSignature.Length; $index++) {
            if ($imageBytes[$index] -ne $pngSignature[$index]) { throw "VMware capture is not a PNG image. Evidence: $runDir" }
        }
        if ($imageBytes.Length -lt 5000) { throw "VMware capture is unexpectedly small ($($imageBytes.Length) bytes). Evidence: $runDir" }
    }
    if ((Get-FileSha $bootFlat) -ne $bootInitialHash) { throw 'Read-only boot disk changed during guest run.' }
    $serviceAfterBytes = [IO.File]::ReadAllBytes($serviceFlat)
    $serviceAfterHash = Get-FileSha $serviceFlat
    $serviceChangedLbas = @(Get-ChangedLbas $serviceInitialBytes $serviceAfterBytes)
    $outsidePackageWindow = @($serviceChangedLbas | Where-Object { $_ -lt 256 -or $_ -gt 2303 })
    if ($outsidePackageWindow.Count -ne 0) {
        throw "Service disk changed outside the package-store window 256..2303: $($outsidePackageWindow -join ','). Evidence: $runDir"
    }
    $after = @(Get-RunningVmList)
    if ((@($baseline) -join "`n") -cne (@($after) -join "`n")) { throw 'VMware running-VM inventory did not return to baseline.' }

    [IO.File]::WriteAllText((Join-Path $runDir 'm33-vmware-result.txt'), @(
        $(if ($QwenSmoke) {'PASS verified Qwen disk, guest inference and follow-up, desktop input wait.'} elseif ($Qwen) {'PASS verified Qwen disk, mapping and desktop input wait.'} elseif ($DesktopBoot) { 'PASS desktop boot, PS/2 initialization and input wait only.' } elseif ($M33Input) { 'PASS: VMware M33 GOP, UI_DRAW, IRQ1, and UI_WAIT_EVENT guest markers verified.' } else { 'PASS: VMware M33 GOP, UI_DRAW, signed package install, UI_SUBMIT_REQUEST, and workspace-filtered UI_LIST_TASKS markers verified.' }),
        "serial sha256 $(Get-FileSha $serial)",
        $(if ($null -eq $captureWarning) { "capture sha256 $(Get-FileSha $capture) bytes $($imageBytes.Length)" } else { "capture unavailable: $captureWarning" }),
        "boot disk sha256 $bootInitialHash (unchanged)",
        "service disk sha256 $serviceInitialHash -> $serviceAfterHash changed_lbas=$($serviceChangedLbas.Count) allowed=256..2303",
        'VMware running-VM inventory restored to baseline.'
    ) -join [Environment]::NewLine,[Text.Encoding]::ASCII)
    Get-Content -LiteralPath (Join-Path $runDir 'm33-vmware-result.txt')
    Get-Content -LiteralPath $serial | Where-Object { $_ -match '^AIOS (M33|AR5 DEVICE|TASK WORKFLOW)' }
    if ($null -eq $captureWarning) { "CAPTURE=$capture" } else { 'CAPTURE=UNAVAILABLE' }
    "EVIDENCE=$runDir"
}
finally {
    if ($started) {
        $active = @(Get-RunningVmList)
        if ($active | Where-Object { $_ -ieq $vmx }) {
            & $Vmrun -T ws stop $vmx hard | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "Could not stop the fresh VM during cleanup: $vmx" }
        }
        $afterCleanup = @(Get-RunningVmList)
        if ((@($baseline) -join "`n") -cne (@($afterCleanup) -join "`n")) { throw "VMware inventory changed during cleanup. Evidence: $runDir" }
    }
}

