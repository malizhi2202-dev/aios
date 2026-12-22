# A one-time, guarded switch from the verified restored 0097 workspace to 0101-C4FIX.
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath '.').Path
if($root -ne (Resolve-Path -LiteralPath "$PSScriptRoot/../../../..").Path){throw 'Run at the repository root'}
$out=(Resolve-Path -LiteralPath 'output').Path
if($out -ne (Join-Path $root 'output')){throw 'unexpected output directory'}
$stash=Join-Path $out 'aios-lab-previous-0101'
$save=Join-Path $out 'aios-lab-before-return-0101'
$manifest='docs/benchmark/records/lab-q8-restore-0097-0098'
$before=Get-Content -LiteralPath "$manifest/solo97/before.json" -Raw | ConvertFrom-Json -AsHashtable
$snap=(Get-Content -LiteralPath "$manifest/recovered.json" -Raw | ConvertFrom-Json -AsHashtable)['0097']
$oldBins=(Get-Content -LiteralPath "$manifest/solo97/verified.json" -Raw | ConvertFrom-Json -AsHashtable).bins
$freeze=Get-Content -LiteralPath 'docs/benchmark/inference-sets/records/0101-q8-strip/confirm/freeze.sha256'
$files=@($before.Keys | Where-Object { $_.StartsWith('aios-inference-lab/src/host/qwen4/') -or $_ -eq 'tools/Build-Qwen4Dx.cmd' })
$trees='35-lab-src','aios-lab'
function Confirm-AiosLabDigest([string]$Path,[string]$Digest) {
    if((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ne $Digest){throw "Digest mismatch $Path"}
}
if((Test-Path -LiteralPath $save) -or $files.Count -ne 11 -or $freeze.Count -ne 37){throw 'unexpected manifest or existing backup'}
foreach($path in @($out,$stash,"$root/aios-inference-lab","$root/tools","$out/aios-lab","$out/35-lab-src")){
    if((Get-Item -LiteralPath $path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint){throw $path}
}
foreach($path in @($stash,"$root/aios-inference-lab/src","$out/aios-lab","$out/35-lab-src")){
    if(Get-ChildItem -LiteralPath $path -Recurse -Force -Attributes ReparsePoint){throw "unexpected link in $path"}
}
foreach($name in $trees) {
    $current=(Resolve-Path -LiteralPath "$out/$name").Path
    if($current -ne (Join-Path $out $name) -or !$current.StartsWith($root+'\output\')){throw $current}
    if(!(Test-Path -LiteralPath "$stash/$name" -PathType Container)){throw $name}
}
foreach($f in $snap.sources.Keys){Confirm-AiosLabDigest $f $snap.sources[$f]}
foreach($f in $oldBins.Keys){Confirm-AiosLabDigest "output/aios-lab/release/$f" $oldBins[$f]}
foreach($f in $files){
    if($f -match '\.\.|\\|:'){throw $f}
    Confirm-AiosLabDigest "$stash/source/$f" $before[$f]
    if(!$snap.sources.ContainsKey($f) -and (Test-Path -LiteralPath $f)){throw "preserve local file $f"}
}
foreach($row in $freeze){
    $sha,$f=$row -split '\s+',2
    $f=$f.Substring(2).Replace('\','/')
    if($files -contains $f){Confirm-AiosLabDigest "$stash/source/$f" $sha}
    elseif($f.StartsWith('output/aios-lab/')){Confirm-AiosLabDigest (Join-Path $stash $f.Substring(7)) $sha}
    else {Confirm-AiosLabDigest $f $sha}
}
# Prepare an independent copy of the afternoon build. No overwrites of archived artifacts.
New-Item -ItemType Directory -Path $save | Out-Null
foreach($name in $trees){
    Copy-Item -LiteralPath "$stash/$name" -Destination "$save/ready-$name" -Recurse -Force
}
foreach($f in $files){
    if(Test-Path -LiteralPath $f){
        New-Item -ItemType Directory -Path (Split-Path "$save/source/$f" -Parent) -Force | Out-Null
        Copy-Item -LiteralPath $f -Destination "$save/source/$f"
        Confirm-AiosLabDigest "$save/source/$f" $snap.sources[$f]
    }
}
foreach($name in $trees){
    Move-Item -LiteralPath (Join-Path $out $name) -Destination (Join-Path $save $name)
    Move-Item -LiteralPath (Join-Path $save "ready-$name") -Destination (Join-Path $out $name)
}
foreach($f in $files){
    Copy-Item -LiteralPath "$stash/source/$f" -Destination $f
    Confirm-AiosLabDigest $f $before[$f]
    Write-Output "restored $f"
}
foreach($row in $freeze){
    $sha,$path=$row -split '\s+',2
    Confirm-AiosLabDigest $path $sha
}
Write-Output "verified $($freeze.Count) afternoon fingerprints, original 0097 build retained in $save"
