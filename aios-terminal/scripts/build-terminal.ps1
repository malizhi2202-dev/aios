# PowerShell 7. Creates a separate virtual machine. Never edits the desktop VM.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OutDir,
    [string]$ModelDisk="$PSScriptRoot\..\dist\model.vmdk",
    [ValidateSet(4,8,12,16)][int]$Cpus=12,
    [ValidateSet(2048,3072)][int]$MemoryMiB=3072,
    [switch]$Benchmark
)
$ErrorActionPreference='Stop'
if(Test-Path -LiteralPath $OutDir){throw 'Choose a new output directory'}
$model=(Resolve-Path -LiteralPath $ModelDisk).Path
if($model -match '["\r\n]' -or (Get-Content -LiteralPath $model) -notcontains 'RW 4878336 FLAT "model-flat.vmdk" 0'){throw 'Expected the verified Qwen flat model disk'}
$dest=(New-Item -ItemType Directory -Path $OutDir).FullName
$feature=if($Benchmark){'terminal-bench'}else{'guest-qwen'}
$target=Join-Path (Split-Path $PSScriptRoot) 'target/terminal-build'
Push-Location (Split-Path $PSScriptRoot)
try {
    cargo rustc --offline --release --target-dir $target --target x86_64-unknown-uefi --bin aios-terminal --features $feature -- -C opt-level=3 -C target-feature=+sse,+sse2,+avx,+avx2,+fma,-soft-float -C lto=off
    if($LASTEXITCODE){throw 'Terminal compilation failed'}
    $efi=Join-Path $dest 'terminal.efi'
    Copy-Item "$target/x86_64-unknown-uefi/release/aios-terminal.efi" $efi
    & "$PSScriptRoot/../../desktop-c/scripts/build-task-vmware-bootdisk.ps1" -TerminalOnly -BootVmdk "$dest/boot.vmdk" -EfiFile $efi
    @"
.encoding = "UTF-8"
config.version = "8"
virtualHW.version = "16"
displayName = "AIOS Terminal $Cpus CPU ($feature)"
guestOS = "other-64"
firmware = "efi"
uefi.secureBoot.enabled = "FALSE"
memsize = "$MemoryMiB"
numvcpus = "$Cpus"
mks.enable3d = "FALSE"
scsi0.present = "TRUE"
scsi0.virtualDev = "lsilogic"
scsi0:0.present = "TRUE"
scsi0:0.fileName = "boot.vmdk"
scsi0:0.startConnected = "TRUE"
scsi0:1.present = "TRUE"
scsi0:1.fileName = "$model"
scsi0:1.mode = "independent-nonpersistent"
scsi0:1.startConnected = "TRUE"
serial0.present = "TRUE"
serial0.fileType = "file"
serial0.fileName = "guest.log"
serial0.startConnected = "TRUE"
usb.present = "FALSE"
ethernet0.present = "FALSE"
sound.present = "FALSE"
floppy0.present = "FALSE"
"@ | Set-Content "$dest/AIOS-Terminal.vmx" -Encoding utf8
    Write-Output "Open $dest/AIOS-Terminal.vmx"
} finally { Pop-Location }
