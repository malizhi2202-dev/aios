param([ValidatePattern('^[\w-]+$')][string]$Run='sky-power')
$ErrorActionPreference='Stop'
$dir=(Resolve-Path "output/$Run").Path
$src=Get-Content "$PSScriptRoot/read.rs" -Raw
$original='&[0, 16, 2, 18, 4, 20, 6, 22]'
if($src.Split($original,[StringSplitOptions]::None).Count -ne 2){throw 'probe changed'}
$sets=@{4='&[0, 16, 2, 18]';12='&[0, 16, 2, 18, 4, 20, 6, 22, 8, 24, 10, 26]'}
foreach($n in 4,12){
 if(Test-Path "$dir/probe$n.*"){throw 'probe exists'}
 $src.Replace($original,$sets[$n]) | Out-File "$dir/probe$n.rs" -Encoding utf8 -NoClobber
 rustc +stable-x86_64-pc-windows-gnu --edition=2024 -C opt-level=3 -C target-cpu=native -C panic=abort "$dir/probe$n.rs" -o "$dir/probe$n.exe"
 if($LASTEXITCODE){throw 'build error'}
}
Get-FileHash -LiteralPath "$dir/probe4.exe","$dir/read.exe","$dir/probe12.exe" | Select-Object Hash,@{n='Name';e={Split-Path $_.Path -Leaf}} | ConvertTo-Csv | Out-File "$dir/sweep-hashes.csv" -NoClobber -Encoding utf8
$i=0
foreach($n in 4,8,12,12,8,4){
 $exe=if($n -eq 8){"$dir/read.exe"}else{"$dir/probe$n.exe"}
 & $exe probe 131072 | Out-File "$dir/sweep-$i-$n.tsv" -Encoding utf8 -NoClobber
 if($LASTEXITCODE){throw 'read failure'}
 $i++
}
Get-Date -Format o
