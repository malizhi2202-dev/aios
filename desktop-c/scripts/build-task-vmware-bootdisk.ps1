param(
    [Parameter(Mandatory=$true)][string]$BootVmdk,
    [Parameter(Mandatory=$true)][string]$EfiFile,
    [string]$RootFile,
    [switch]$TerminalOnly
)
$ErrorActionPreference = 'Stop'

function Set-U16([byte[]]$Bytes, [int]$Offset, [uint16]$Value) {
    [Array]::Copy([BitConverter]::GetBytes($Value), 0, $Bytes, $Offset, 2)
}
function Set-U32([byte[]]$Bytes, [int]$Offset, [uint32]$Value) {
    [Array]::Copy([BitConverter]::GetBytes($Value), 0, $Bytes, $Offset, 4)
}
function Set-U64([byte[]]$Bytes, [int]$Offset, [uint64]$Value) {
    [Array]::Copy([BitConverter]::GetBytes($Value), 0, $Bytes, $Offset, 8)
}
function Get-Crc32([byte[]]$Bytes) {
    [long]$value = 4294967295
    foreach ($byte in $Bytes) {
        $value = $value -bxor [long]$byte
        for ($bit = 0; $bit -lt 8; $bit++) {
            if (($value -band 1) -ne 0) { $value = ($value -shr 1) -bxor 3988292384L }
            else { $value = $value -shr 1 }
        }
    }
    return [uint32]($value -bxor 4294967295L)
}
function Set-FatEntry([byte[]]$Directory, [int]$Offset, [string]$Base, [string]$Extension, [byte]$Attributes, [uint16]$Cluster, [uint32]$Size) {
    $shortName = [Text.Encoding]::ASCII.GetBytes(($Base.PadRight(8).Substring(0,8) + $Extension.PadRight(3).Substring(0,3)))
    [Array]::Copy($shortName, 0, $Directory, $Offset, 11)
    $Directory[$Offset + 11] = $Attributes
    Set-U16 $Directory ($Offset + 26) $Cluster
    Set-U32 $Directory ($Offset + 28) $Size
}
function Add-FatFile([byte[]]$Content) {
    $clustersNeeded = [Math]::Max(1, [int][Math]::Ceiling($Content.Length / $script:clusterBytes))
    if ($script:nextCluster + $clustersNeeded -ge $script:clusterCount + 2) { throw 'FAT volume is full' }
    $firstCluster = $script:nextCluster
    for ($index = 0; $index -lt $clustersNeeded; $index++) {
        $cluster = $firstCluster + $index
        if ($index + 1 -eq $clustersNeeded) { $script:fat[$cluster] = 0xFFFF }
        else { $script:fat[$cluster] = [uint16]($cluster + 1) }
        $sourceOffset = $index * $script:clusterBytes
        $copyLength = [Math]::Min($script:clusterBytes, $Content.Length - $sourceOffset)
        $target = $script:partitionOffset + $script:dataStartSector * $script:sectorBytes + ($cluster - 2) * $script:clusterBytes
        [Array]::Copy($Content, $sourceOffset, $script:disk, $target, $copyLength)
    }
    $script:nextCluster += $clustersNeeded
    return [uint16]$firstCluster
}

if ((Get-Crc32 ([Text.Encoding]::ASCII.GetBytes('123456789'))) -ne [uint32]3421780262) { throw 'CRC32 self-check failed' }
if (!$TerminalOnly -and !$RootFile) { throw "Missing RootFile" }
if ($TerminalOnly -and $RootFile) { throw "Terminal image cannot contain a root bundle" }
foreach ($file in @($EfiFile,$RootFile)) {
    if (!$file -and $TerminalOnly) { continue }
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Required boot file missing: $file" }
}
$efi = [IO.File]::ReadAllBytes((Resolve-Path -LiteralPath $EfiFile))
[byte[]]$root = @()
if (!$TerminalOnly) { $root = [IO.File]::ReadAllBytes((Resolve-Path -LiteralPath $RootFile)) }
if ($efi.Length -eq 0 -or (!$TerminalOnly -and $root.Length -eq 0)) { throw 'Boot files must be non-empty' }
if ($root.Length -gt 1024KB) { throw 'Root bundle exceeds firmware buffer' }

$script:sectors = 12288
$script:sectorBytes = 512
$script:disk = [byte[]]::new($script:sectors * $script:sectorBytes)
$espFirst = 2048
$espLast = $script:sectors - 34
$espSectors = $espLast - $espFirst + 1
$script:partitionOffset = $espFirst * $script:sectorBytes

# Protective MBR.
$script:disk[450] = 0xEE
Set-U32 $script:disk 454 1
Set-U32 $script:disk 458 ([uint32]($script:sectors - 1))
$script:disk[510] = 0x55; $script:disk[511] = 0xAA

# Primary and backup GPT entries contain one EFI System Partition.
$entries = [byte[]]::new(128 * 128)
$espType = ([guid]'C12A7328-F81F-11D2-BA4B-00A0C93EC93B').ToByteArray()
$partitionId = ([guid]'2BD8875E-3D8D-4C71-AF73-844A9D0E31C0').ToByteArray()
[Array]::Copy($espType, 0, $entries, 0, 16)
[Array]::Copy($partitionId, 0, $entries, 16, 16)
Set-U64 $entries 32 ([uint64]$espFirst)
Set-U64 $entries 40 ([uint64]$espLast)
$nameBytes = [Text.Encoding]::Unicode.GetBytes('AIOSBOOT')
[Array]::Copy($nameBytes, 0, $entries, 56, $nameBytes.Length)
$entriesCrc = Get-Crc32 $entries
$backupEntriesLba = $script:sectors - 33
[Array]::Copy($entries, 0, $script:disk, 2 * $script:sectorBytes, $entries.Length)
[Array]::Copy($entries, 0, $script:disk, $backupEntriesLba * $script:sectorBytes, $entries.Length)
$diskId = ([guid]'A53099CC-546B-42C3-B60E-C48CC6D856A7').ToByteArray()
foreach ($position in @(
    @{ Lba=1; Current=1; Backup=$script:sectors-1; EntryLba=2 },
    @{ Lba=$script:sectors-1; Current=$script:sectors-1; Backup=1; EntryLba=$backupEntriesLba }
)) {
    $header = [byte[]]::new($script:sectorBytes)
    [Array]::Copy([Text.Encoding]::ASCII.GetBytes('EFI PART'), 0, $header, 0, 8)
    Set-U32 $header 8 65536
    Set-U32 $header 12 92
    Set-U64 $header 24 ([uint64]$position.Current)
    Set-U64 $header 32 ([uint64]$position.Backup)
    Set-U64 $header 40 34
    Set-U64 $header 48 ([uint64]$espLast)
    [Array]::Copy($diskId, 0, $header, 56, 16)
    Set-U64 $header 72 ([uint64]$position.EntryLba)
    Set-U32 $header 80 128
    Set-U32 $header 84 128
    Set-U32 $header 88 $entriesCrc
    $headerCrc = Get-Crc32 $header[0..91]
    Set-U32 $header 16 $headerCrc
    [Array]::Copy($header, 0, $script:disk, $position.Lba * $script:sectorBytes, $script:sectorBytes)
}

# FAT16 ESP, two-sector clusters, and a 512-entry root directory.
$sectorsPerCluster = 2
$reservedSectors = 1
$fatCount = 2
$rootEntries = 512
$rootSectors = ($rootEntries * 32) / $script:sectorBytes
$fatSectors = 60
$script:dataStartSector = $reservedSectors + $fatCount * $fatSectors + $rootSectors
$script:clusterBytes = $sectorsPerCluster * $script:sectorBytes
$script:clusterCount = [int][Math]::Floor(($espSectors - $script:dataStartSector) / $sectorsPerCluster)
$script:fat = [uint16[]]::new($fatSectors * $script:sectorBytes / 2)
$script:fat[0] = 0xFFF8; $script:fat[1] = 0xFFFF; $script:fat[2] = 0xFFFF; $script:fat[3] = 0xFFFF
$script:nextCluster = 4

$bootSector = [byte[]]::new($script:sectorBytes)
$bootSector[0] = 0xEB; $bootSector[1] = 0x3C; $bootSector[2] = 0x90
[Array]::Copy([Text.Encoding]::ASCII.GetBytes('AIOSGPT '), 0, $bootSector, 3, 8)
Set-U16 $bootSector 11 512
$bootSector[13] = [byte]$sectorsPerCluster
Set-U16 $bootSector 14 $reservedSectors
$bootSector[16] = [byte]$fatCount
Set-U16 $bootSector 17 $rootEntries
Set-U16 $bootSector 19 ([uint16]$espSectors)
$bootSector[21] = 0xF8
Set-U16 $bootSector 22 $fatSectors
Set-U16 $bootSector 24 63
Set-U16 $bootSector 26 16
Set-U32 $bootSector 28 ([uint32]$espFirst)
$bootSector[36] = 0x80
$bootSector[38] = 0x29
Set-U32 $bootSector 39 0x20261130
[Array]::Copy([Text.Encoding]::ASCII.GetBytes('AIOSBOOT   '), 0, $bootSector, 43, 11)
[Array]::Copy([Text.Encoding]::ASCII.GetBytes('FAT16   '), 0, $bootSector, 54, 8)
$bootSector[510] = 0x55; $bootSector[511] = 0xAA
[Array]::Copy($bootSector, 0, $script:disk, $script:partitionOffset, $script:sectorBytes)

$rootDirectory = [byte[]]::new($rootSectors * $script:sectorBytes)
Set-FatEntry $rootDirectory 0 'EFI' '' 0x10 2 0
$efiDirectory = [byte[]]::new($script:clusterBytes)
Set-FatEntry $efiDirectory 0 '.' '' 0x10 2 0
Set-FatEntry $efiDirectory 32 '..' '' 0x10 0 0
Set-FatEntry $efiDirectory 64 'BOOT' '' 0x10 3 0
$bootDirectory = [byte[]]::new($script:clusterBytes)
Set-FatEntry $bootDirectory 0 '.' '' 0x10 3 0
Set-FatEntry $bootDirectory 32 '..' '' 0x10 2 0
$efiCluster = Add-FatFile $efi
Set-FatEntry $bootDirectory 64 'BOOTX64' 'EFI' 0x20 $efiCluster ([uint32]$efi.Length)
if (!$TerminalOnly) {
    $rootCluster = Add-FatFile $root
    Set-FatEntry $rootDirectory 32 'AIOSROOT' 'BIN' 0x20 $rootCluster ([uint32]$root.Length)
}

$efiDirectoryTarget = $script:partitionOffset + $script:dataStartSector * $script:sectorBytes
$bootDirectoryTarget = $efiDirectoryTarget + $script:clusterBytes
[Array]::Copy($efiDirectory, 0, $script:disk, $efiDirectoryTarget, $efiDirectory.Length)
[Array]::Copy($bootDirectory, 0, $script:disk, $bootDirectoryTarget, $bootDirectory.Length)
$rootDirectoryTarget = $script:partitionOffset + ($reservedSectors + $fatCount * $fatSectors) * $script:sectorBytes
[Array]::Copy($rootDirectory, 0, $script:disk, $rootDirectoryTarget, $rootDirectory.Length)
$fatBytes = [byte[]]::new($fatSectors * $script:sectorBytes)
for ($index = 0; $index -lt $script:fat.Length; $index++) { Set-U16 $fatBytes ($index * 2) $script:fat[$index] }
for ($copy = 0; $copy -lt $fatCount; $copy++) {
    $fatTarget = $script:partitionOffset + ($reservedSectors + $copy * $fatSectors) * $script:sectorBytes
    [Array]::Copy($fatBytes, 0, $script:disk, $fatTarget, $fatBytes.Length)
}

$flatPath = Join-Path (Split-Path -Parent $BootVmdk) 'boot-flat.vmdk'
[IO.File]::WriteAllBytes($flatPath, $script:disk)
$descriptor = @'
# Disk DescriptorFile
version=1
CID=2bca104e
parentCID=ffffffff
createType="monolithicFlat"
RW 12288 FLAT "boot-flat.vmdk" 0
ddb.adapterType = "lsilogic"
ddb.geometry.cylinders = "32"
ddb.geometry.heads = "16"
ddb.geometry.sectors = "63"
'@
[IO.File]::WriteAllText($BootVmdk, $descriptor + [Environment]::NewLine, [Text.Encoding]::ASCII)

$diskCheck = [IO.File]::ReadAllBytes($flatPath)
if ([Text.Encoding]::ASCII.GetString($diskCheck, $script:sectorBytes, 8) -ne 'EFI PART') { throw 'GPT primary header validation failed' }
if ([Text.Encoding]::ASCII.GetString($diskCheck, $script:partitionOffset + 54, 8) -ne 'FAT16   ' -or $diskCheck[$script:partitionOffset + 510] -ne 0x55 -or $diskCheck[$script:partitionOffset + 511] -ne 0xAA) { throw 'FAT16 boot sector validation failed' }
$headerCrcRead = [BitConverter]::ToUInt32($diskCheck, $script:sectorBytes + 16)
$headerForCheck = [byte[]]$diskCheck[($script:sectorBytes)..($script:sectorBytes + 91)]
Set-U32 $headerForCheck 16 0
if ((Get-Crc32 $headerForCheck) -ne $headerCrcRead) { throw 'GPT header CRC validation failed' }
$espTypeCheck = [BitConverter]::ToString($diskCheck[(2*$script:sectorBytes)..(2*$script:sectorBytes+15)])
if ($espTypeCheck -ne [BitConverter]::ToString($espType)) { throw 'GPT EFI System Partition type validation failed' }

Get-FileHash -LiteralPath $flatPath,$BootVmdk -Algorithm SHA256 | ForEach-Object { '{0} {1}' -f $_.Hash, (Split-Path $_.Path -Leaf) }
Write-Output "AIOS TASK BOOT DISK PASS sectors=$script:sectors esp=$espFirst..$espLast clusters=$script:clusterCount files=$(if($TerminalOnly){1}else{2})"
