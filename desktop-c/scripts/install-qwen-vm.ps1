# Upgrade only the existing Desktop C VM. Never stop it or edit its service disk.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Release,[switch]$CheckOnly,
      [string]$Vmrun='D:\soft\vm\vmrun.exe')
$ErrorActionPreference='Stop'
$vm=(Resolve-Path -LiteralPath "$PSScriptRoot\..\..\VMware\AIOS-Desktop-C").Path
$vmx=Join-Path $vm 'AIOS-Desktop-C.vmx'
$boot=Join-Path $vm 'boot-flat.vmdk'
$releaseDir=(Resolve-Path -LiteralPath $Release).Path
$source=Join-Path $releaseDir 'boot-flat.vmdk'
$result=[IO.File]::ReadAllText("$releaseDir\m33-vmware-result.txt")
$serial=[IO.File]::ReadAllText("$releaseDir\m33-vmware-serial.log")
$hash=(Get-FileHash -LiteralPath $source).Hash
if (!$result.StartsWith('PASS verified Qwen disk, mapping and desktop input wait.') -or
    $result -notmatch "boot disk sha256 $hash \(unchanged\)" -or
    $serial -match 'AIOS QWEN stage=|SELFTEST FAIL' -or
    !$serial.Contains('AIOS QWEN MAP slot=0 weights=RO,NX') -or
    !$serial.Contains('AIOS QWEN SHA256 PASS')) {throw 'Expected a verified, non-smoke Qwen release'}
function Assert-DesktopStopped {
    $running=@(& $Vmrun -T ws list)
    if ($LASTEXITCODE -ne 0) { throw 'Cannot determine VMware inventory' }
    $busy=Get-ChildItem -LiteralPath $vm -Force |
        Where-Object { $_.Name -match '\.(lck|vmss|vmem|vmsn)$|-\d{6}\.vmdk$' }
    if ($running -contains $vmx -or $busy -or
        [IO.File]::ReadAllText($vmx) -match '(?im)^checkpoint\.vmState\s*=\s*"[^"]+') {
        throw 'Desktop C running, locked, suspended or snapshotted. No live upgrade.'
    }
}
$old=[IO.File]::ReadAllText($vmx)
if ($old -notmatch '(?im)^scsi0:0.fileName = "boot.vmdk"' -or $old -match '(?im)^scsi0:1\.' -or
    $old -notmatch '(?im)^memsize = "256"' -or (Get-Item -LiteralPath $boot).Length -ne 16MB) {
    throw 'Unexpected Desktop C layout or already upgraded'
}
$new=($old -replace '(?im)^memsize = "256"','memsize = "3072"').TrimEnd() + [Environment]::NewLine + @"
scsi0:1.present = "TRUE"
scsi0:1.fileName = "model.vmdk"
scsi0:1.mode = "independent-nonpersistent"
scsi0:1.startConnected = "TRUE"
"@ + [Environment]::NewLine
"VERIFIED_BOOT=$hash"
if ($CheckOnly) {return}
Assert-DesktopStopped
$backup="$boot.pre-qwen.bak"
$configBackup="$vmx.pre-qwen.bak"
foreach ($file in @($backup,$configBackup,"$vm\model-flat.vmdk","$vm\model.vmdk")){
    if (Test-Path -LiteralPath $file) {throw "Refuse to replace $file"}
}
$tag=[guid]::NewGuid().ToString('N')
$stage=Join-Path $vm "stage-$tag"
New-Item -ItemType Directory -Path $stage | Out-Null
& "$PSScriptRoot\build-qwen-disk.ps1" -Destination $stage
[IO.File]::Copy($source,"$stage\boot.tmp")
[IO.File]::WriteAllText("$stage\desktop.tmp",$new,[Text.UTF8Encoding]::new($false))
if ((Get-FileHash -LiteralPath "$stage\boot.tmp").Hash -ne $hash) {throw 'Boot copy mismatch'}
Assert-DesktopStopped
if ([IO.File]::ReadAllText($vmx) -cne $old) {throw 'Configuration changed while staging'}
$service=(Get-FileHash -LiteralPath "$vm\service-flat.vmdk").Hash
[IO.File]::Move("$stage\model-flat.vmdk","$vm\model-flat.vmdk")
[IO.File]::Move("$stage\model.vmdk","$vm\model.vmdk")
try {
    [IO.File]::Replace("$stage\boot.tmp",$boot,$backup)
    [IO.File]::Replace("$stage\desktop.tmp",$vmx,$configBackup)
    if ((Get-FileHash -LiteralPath $boot).Hash -ne $hash -or
        (Get-FileHash -LiteralPath "$vm\service-flat.vmdk").Hash -ne $service -or
        [IO.File]::ReadAllText($vmx) -cne $new) {throw 'Post-install verification failed'}
} catch {
    Assert-DesktopStopped
    if (Test-Path -LiteralPath $configBackup) {[IO.File]::Replace($configBackup,$vmx,"$stage\desktop.failed")}
    if (Test-Path -LiteralPath $backup) {[IO.File]::Replace($backup,$boot,"$stage\boot.failed")}
    [IO.File]::Move("$vm\model.vmdk","$stage\model.vmdk")
    [IO.File]::Move("$vm\model-flat.vmdk","$stage\model-flat.vmdk")
    throw
}
"INSTALLED=$vmx"
"SERVICE_UNCHANGED=$service"
