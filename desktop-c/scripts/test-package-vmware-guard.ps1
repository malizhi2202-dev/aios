param([string]$TemplatePath)
$ErrorActionPreference = 'Stop'

function Assert-SafePackageVmTemplate([string]$Text) {
    if ($Text -match '(?i)physicaldrive|\.vmdk' -or
        $Text -match '(?im)^(?:ide0:0|scsi\d+:\d+)\.[^=]+\s*=') {
        throw 'VMware template contains a physical or pre-existing disk declaration.'
    }
    if ($Text -notmatch '(?im)^ide1:0\.deviceType\s*=\s*"cdrom-image"\s*$' -or
        $Text -notmatch '(?im)^ide1:0\.fileName\s*=\s*"aios-x86_64\.iso"\s*$') {
        throw 'VMware template must name only the package test ISO as its boot device.'
    }
}

$safe = @'
ide1:0.present = "TRUE"
ide1:0.deviceType = "cdrom-image"
ide1:0.fileName = "aios-x86_64.iso"
ethernet0.present = "FALSE"
'@
Assert-SafePackageVmTemplate $safe

$unsafeCases = @(
    $safe + "`nide0:0.present = `"TRUE`"`nide0:0.fileName = `"existing.vmdk`"",
    $safe + "`nscsi0:0.fileName = `"disk.raw`"",
    $safe + "`nide0:0.fileName = `"\\.\PhysicalDrive0`""
)
foreach ($candidate in $unsafeCases) {
    $rejected = $false
    try { Assert-SafePackageVmTemplate $candidate } catch { $rejected = $true }
    if (-not $rejected) { throw 'Unsafe VMware fixture was accepted.' }
}

if (-not $TemplatePath) {
    $repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $TemplatePath = Join-Path $repoRoot 'VMware\AIOS-FS-C3B1\AIOS-FS-C3B1.vmx'
}
if (Test-Path -LiteralPath $TemplatePath) {
    $existing = Get-Content -LiteralPath $TemplatePath -Raw
    $rejected = $false
    try { Assert-SafePackageVmTemplate $existing } catch { $rejected = $true }
    if (-not $rejected) { throw 'The existing VMX was unexpectedly accepted for a fresh package guest.' }
    Write-Output 'AIOS VMWARE GUARD REJECTED EXISTING TEMPLATE'
} else {
    Write-Output 'AIOS VMWARE GUARD EXISTING TEMPLATE NOT FOUND'
}
Write-Output 'AIOS VMWARE GUARD PASS physicalDrive=REJECTED existing_disk=REJECTED'
