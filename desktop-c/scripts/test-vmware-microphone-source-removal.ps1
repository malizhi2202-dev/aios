param([switch]$Execute, [switch]$Arm)

$ErrorActionPreference = 'Stop'
$micId = 'SWD\MMDEVAPI\{0.0.1.00000000}.{DACD089D-63FA-48F7-A351-F3CCE2F8DB0E}'
$micName = '麦克风阵列 (Realtek(R) Audio)'
$vmx = 'D:\ai\aios\M33-NATIVE-WORKBENCH\dist\m33-vmware-hda-read-20261202\AIOS-M33-HDA-PROBE.vmx'
$serial = Join-Path (Split-Path $vmx) 'm33-vmware-serial.log'
$vmrun = 'D:\soft\vm\vmrun.exe'

function Read-Mic {
    $device = Get-PnpDevice -InstanceId $micId -ErrorAction Stop
    if ($device.FriendlyName -ne $micName) {
        throw "Unexpected endpoint: $($device.FriendlyName)"
    }
    return $device
}

$device = Read-Mic
if ($device.Status -ne 'OK') { throw "Microphone precondition failed: $($device.Status)" }
$running = & $vmrun list
if ($LASTEXITCODE -ne 0 -or $running -notcontains $vmx) { throw 'Dedicated AIOS VM is not running' }
if (-not (Test-Path -LiteralPath $serial)) { throw 'Current AIOS serial log missing' }

if (-not $Execute) {
    Write-Output "DRY RUN: target=$micName id=$micId status=$($device.Status) vm=$vmx"
    Write-Output 'Requires a current AUDIO START, or -Arm to await a fresh one, and explicit user approval before -Execute.'
    exit 0
}

$baseline = (Get-Content -LiteralPath $serial).Length
$deadline = (Get-Date).AddSeconds(60)
if ($Arm) { Write-Output "ARMED $(Get-Date -Format o) waiting for fresh guest AUDIO START" }
do {
    $lines = Get-Content -LiteralPath $serial
    $start = -1
    $stop = -1
    for ($i = 0; $i -lt $lines.Length; $i++) {
        if ($lines[$i] -match 'AIOS M33 AUDIO START slot=0') { $start = $i }
        if ($lines[$i] -match 'AIOS M33 AUDIO STOP slot=0') { $stop = $i }
    }
    if ($start -gt $stop -and (-not $Arm -or $start -ge $baseline)) { break }
    if (-not $Arm) { throw 'No active AIOS microphone capture in current serial log' }
    Start-Sleep -Milliseconds 100
} while ((Get-Date) -lt $deadline)
if ($start -le $stop -or ($Arm -and $start -lt $baseline)) {
    throw 'No fresh AIOS microphone capture appeared within 60 seconds'
}
if ((Get-Item -LiteralPath $serial).LastWriteTime -lt (Get-Date).AddSeconds(-5)) {
    throw 'AIOS capture log is stale'
}

$attemptedDisable = $false
try {
    $attemptedDisable = $true
    Disable-PnpDevice -InstanceId $micId -Confirm:$false -ErrorAction Stop | Out-Null
    Write-Output "MIC DISABLED $(Get-Date -Format o)"
    Start-Sleep -Seconds 2
} finally {
    if ($attemptedDisable) {
        $needsEnable = $true
        try { $needsEnable = (Read-Mic).Status -ne 'OK' } catch { }
        if ($needsEnable) {
            Enable-PnpDevice -InstanceId $micId -Confirm:$false -ErrorAction Stop | Out-Null
        }
        Write-Output "MIC RESTORE ATTEMPTED $(Get-Date -Format o)"
    }
}

$restored = Read-Mic
if ($restored.Status -ne 'OK') { throw "Microphone restoration failed: $($restored.Status)" }
Write-Output "RESTORE VERIFIED status=$($restored.Status)"
