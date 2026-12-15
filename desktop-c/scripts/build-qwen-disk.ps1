# Create a flat VMware extent from a local, pinned GGUF. Never modify the source.
[CmdletBinding()]
param([string]$Source = "$PSScriptRoot\..\..\models\Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
      [string]$Destination = "$PSScriptRoot\..\dist\qwen-model")
$ErrorActionPreference='Stop'
New-Item -Path $Destination -ItemType Directory -Force | Out-Null
$extent=Join-Path $Destination 'model-flat.vmdk'
$descriptor=Join-Path $Destination 'model.vmdk'
$length=2497281120L
$size=[long]([Math]::Ceiling($length / 1MB)*1MB)
if (!(Test-Path -LiteralPath $extent)) {
    $tmp=Join-Path $Destination "model-$([guid]::NewGuid()).tmp"
    if ((Get-Item -LiteralPath $Source).Length -ne $length) {throw 'Wrong model length'}
    [IO.File]::Copy((Resolve-Path -LiteralPath $Source).Path,$tmp,$false)
    if ((Get-FileHash -LiteralPath $tmp).Hash -ne '3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597') {throw "Qwen digest mismatch on $tmp"}
    $stream=[IO.File]::OpenWrite($tmp)
    try {$stream.SetLength($size)} finally {$stream.Dispose()}
    [IO.File]::Move($tmp,$extent)
}
if ((Get-Item -LiteralPath $extent).Length -ne $size) {throw 'Unexpected model extent size'}
$text=@"
# Disk DescriptorFile
version=1
CID=3605803b
parentCID=ffffffff
createType="monolithicFlat"
RW $($size/512) FLAT "model-flat.vmdk" 0
ddb.adapterType = "lsilogic"
ddb.geometry.cylinders = "$($size/1MB)"
ddb.geometry.heads = "64"
ddb.geometry.sectors = "32"
"@
if (!(Test-Path -LiteralPath $descriptor)) {[IO.File]::WriteAllText($descriptor,$text+[Environment]::NewLine,[Text.Encoding]::ASCII)}
Write-Output "MODEL_DISK=$descriptor SIZE=$size"