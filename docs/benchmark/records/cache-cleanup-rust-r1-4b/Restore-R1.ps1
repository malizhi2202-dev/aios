# Rebuild independent test disks. Without -Name or -All, only verify the archive.
[CmdletBinding(DefaultParameterSetName='Verify')]
param(
    [Parameter(Mandatory,ParameterSetName='One')][string]$Name,
    [Parameter(Mandatory,ParameterSetName='All')][switch]$All
)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\..\..')).Path
$dest=Join-Path $root 'R1-CONCURRENT-INFERENCE\dist\ar5-qemu'
$folder=Get-Item -LiteralPath $dest
while($folder){
    if($folder.Attributes -band [IO.FileAttributes]::ReparsePoint){throw "Unexpected link $($folder.FullName)"}
    $folder=$folder.Parent
}
$expected='162A346995281733AE2126ECC3EEB6DE0DA43B4294E5B45E2B314A0C4CB24B61'
$rows=@(Import-Csv -LiteralPath (Join-Path $PSScriptRoot 'raw.csv'))
if($rows.Count -ne 1648 -or ($rows.Name | Sort-Object -Unique).Count -ne 1648){throw 'Check the disk inventory'}
foreach($row in $rows){
    if($row.Name -cnotmatch '^r1-[a-zA-Z0-9_.-]+\.raw$' -or $row.SHA256 -ne $expected -or $row.Bytes -ne '4194304'){throw 'Unexpected disk entry'}
}
$stream=[IO.File]::OpenRead((Join-Path $PSScriptRoot 'fixture.raw.gz'))
$mem=[IO.MemoryStream]::new()
try {
    $gz=[IO.Compression.GZipStream]::new($stream,[IO.Compression.CompressionMode]::Decompress)
    try{$gz.CopyTo($mem)}finally{$gz.Dispose()}
    $mem.Position=0
    if($mem.Length -ne 4MB -or (Get-FileHash -InputStream $mem -Algorithm SHA256).Hash -ne $expected){throw 'Corrupt archive'}
    $bytes=$mem.ToArray()
}finally{$mem.Dispose();$stream.Dispose()}
if(!$Name -and !$All){Write-Output "Verified $($rows.Count) names and the 4 MiB template $expected";return}
if($Name){
    $rows=@($rows | Where-Object Name -CEQ $Name)
    if($rows.Count -ne 1){throw 'Unknown disk name'}
}
$count=0
foreach($row in $rows){
    $path=Join-Path $dest $row.Name
    if(Test-Path -LiteralPath $path){continue}
    $file=[IO.File]::Open($path,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
    try{$file.Write($bytes,0,$bytes.Length)}finally{$file.Dispose()}
    if((Get-FileHash -LiteralPath $path).Hash -ne $expected){throw "Verification failed $path"}
    [IO.File]::SetLastWriteTimeUtc($path,[DateTime]::new([long]$row.LastWriteTicks,[DateTimeKind]::Utc))
    $count++
}
Write-Output "Restored $count independent disks. Existing files unchanged."
