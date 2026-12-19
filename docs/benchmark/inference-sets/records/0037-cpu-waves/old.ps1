$d='docs/benchmark/inference-sets/records/0037-cpu-waves'
$old='docs/benchmark/inference-sets/records/0036-cpu-guided'
$closed=Get-Content "$old/quality.tsv" -Encoding utf8
$open=Get-Content 'docs/benchmark/inference-sets/0036-2e89d7337b82c6a7.tsv' -Encoding utf8
if(Test-Path "$d/old.tsv"){throw 'old.tsv exists'}
$closed[0] | Set-Content "$d/old.tsv" -Encoding utf8
$i=0
foreach($line in $closed[8],$closed[9],$closed[12],$closed[15],$closed[4],$open[4],$open[9],$open[20]){
    $row=$line.Split([char]9)
    $row[0]='0'
    $row[1]=$i
    $row[2]=$i+1
    $i++
    ($row -join [char]9) |Add-Content "$d/old.tsv" -Encoding utf8
}
& "$d/run.ps1" -Cases @('mix-8','q8-8') -Old
& "$d/full.ps1"
& "$d/run.ps1" -Cases @('mix-1','q8-1') -Repeat
