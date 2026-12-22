# Switch only from the validated 0101-C4FIX tree. Retain 0101 and both independent snapshots.
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath '.').Path
if($root -ne (Resolve-Path -LiteralPath "$PSScriptRoot/../../../..").Path){throw 'Use repository root'}
$out=Join-Path $root 'output'
$src=Join-Path $out 'aios-lab-recovered\0098'
$store=Join-Path $out 'aios-lab-before-active-0098'
$lab='aios-inference-lab/src/host/qwen4'
$target=(Get-Content -LiteralPath 'docs/benchmark/records/lab-q8-restore-0097-0098/recovered.json' -Raw | ConvertFrom-Json -AsHashtable)['0098']
$old=Get-Content -LiteralPath 'docs/benchmark/inference-sets/records/0101-q8-strip/confirm/freeze.sha256'
$original=Get-Content -LiteralPath 'docs/benchmark/inference-sets/records/0098-q8-layout/freeze.sha256'
function Confirm-AiosSnapshotFile([string]$Path,[string]$Digest) {
    if((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ne $Digest){throw "Unexpected digest $Path"}
}
$dirs='35-lab-src','aios-lab'
$changed='mod.rs','model.rs','waves.rs','waves/joint.rs'
if((Test-Path -LiteralPath $store) -or $old.Count -ne 37 -or $original.Count -ne 35 -or $target.sources.Count -ne 36){throw 'recheck workspace'}
foreach($path in @($out,"$out/aios-lab-recovered",$src,"$root/aios-inference-lab","$out/aios-lab","$out/35-lab-src")){
    if((Get-Item -LiteralPath $path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint){throw $path}
}
foreach($path in @($src,"$root/aios-inference-lab/src","$out/aios-lab","$out/35-lab-src")){
    if(Get-ChildItem -LiteralPath $path -Recurse -Force -Attributes ReparsePoint){throw "unexpected link $path"}
}
foreach($name in $dirs){
    $live=(Resolve-Path -LiteralPath "$out/$name").Path
    if($live -ne (Join-Path $out $name) -or !$live.StartsWith($root+'\output\')){throw $live}
}
foreach($row in $old){$sha,$f=$row -split '\s+',2; Confirm-AiosSnapshotFile $f $sha}
foreach($row in $original){
    $sha,$f=$row -split '\s+',2
    if(!$f.StartsWith('.\output\')){Confirm-AiosSnapshotFile "$src/$f" $sha}
}
foreach($file in $target.sources.Keys) {
    Confirm-AiosSnapshotFile "$src/$file" $target.sources[$file]
    if($file -notin ($changed | ForEach-Object {"$lab/$_"})){Confirm-AiosSnapshotFile $file $target.sources[$file]}
}
$tail=(Resolve-Path -LiteralPath "$lab/waves/tail.rs").Path
if($tail -ne [IO.Path]::GetFullPath("$root/$lab/waves/tail.rs")){throw $tail}
New-Item -ItemType Directory -Path "$store/source/waves" | Out-Null
foreach($name in $dirs){
    Copy-Item -LiteralPath "$src/output/$name" -Destination "$store/ready-$name" -Recurse -Force
}
foreach($file in $target.artifacts.Keys){
    Confirm-AiosSnapshotFile "$store/ready-aios-lab/release/$file" $target.artifacts[$file]
}
foreach($name in $changed){Copy-Item -LiteralPath "$lab/$name" -Destination "$store/source/$name"}
Move-Item -LiteralPath $tail -Destination "$store/source/waves/tail.rs"
foreach($name in $changed){Copy-Item -LiteralPath "$src/$lab/$name" -Destination "$lab/$name"}
foreach($name in $dirs){
    Move-Item -LiteralPath (Join-Path $out $name) -Destination (Join-Path $store $name)
    Move-Item -LiteralPath (Join-Path $store "ready-$name") -Destination (Join-Path $out $name)
}
foreach($file in $target.sources.Keys){Confirm-AiosSnapshotFile $file $target.sources[$file]}
foreach($file in $target.artifacts.Keys){Confirm-AiosSnapshotFile "output/aios-lab/release/$file" $target.artifacts[$file]}
Write-Output "0098 verified 33 original source/build entries, 36 snapshot files, 2 rebuilt binaries. 0101 retained in $store."
