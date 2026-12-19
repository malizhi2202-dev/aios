$Cases=@('q8-8','mix-8')
$ErrorActionPreference='Stop'
$d='docs/benchmark/inference-sets/records/0037-cpu-waves'
$b='output/cpu-0037'
$set="$d/full.tsv"
$env:AIOS_QWEN4_EXE="$b/qwen4.exe"
$env:AIOS_CPU_HEADER='1'
$env:AIOS_Q4_THREADS='8'
$env:AIOS_CPU_KV='fp32'
foreach($v in 'AIOS_Q4_MTP','AIOS_CPU_AUTO','AIOS_CPU_GUIDE','AIOS_CPU_LAYOUT_AUTO','AIOS_CPU_DOWN_COLUMNS','AIOS_CPU_CHANNEL_MODE','AIOS_CPU_MIXED_DIR','AIOS_CPU_EXPERT_MIB','AIOS_Q4_BUFFERED','AIOS_CPU_NO_PIN','AIOS_CPU_TILE_MODE','AIOS_CPU_REBALANCE'){
    if(Test-Path "Env:$v"){Remove-Item -LiteralPath "Env:$v"}
}
foreach($case in $Cases){
    $mode,$width=$case.Split('-')
    if($mode -notin 'q8','mix' -or $width -notin '1','2','4','8'){throw 'invalid case'}
    $env:AIOS_CPU_RESIDUAL_DIR=if($mode -eq 'mix'){"$b/residual"}else{$null}
    $env:AIOS_CPU_WAVE=$width
    if(Test-Path "$d/full-$case.txt"){throw 'refusing to overwrite evidence'}
    node tools/qwen4-cpu.cjs "--set=$set" 64 88 *> "$d/full-$case.txt"
    if($LASTEXITCODE -or (Select-String '^done=' "$d/full-$case.txt").Count -ne 8){throw "incomplete $case"}
    Write-Output "completed $case"
}
