$ErrorActionPreference='Stop'
$d='docs/benchmark/inference-sets/records/0039-cpu-joint'
$b='output/cpu-0039'
$set='docs/benchmark/inference-sets/records/0037-cpu-waves/full.tsv'

$env:AIOS_QWEN4_EXE="$b/qwen4.exe"
$env:AIOS_CPU_HEADER='0'
$env:AIOS_Q4_THREADS='8'
$env:AIOS_CPU_KV='fp32'
foreach($v in 'AIOS_CPU_JOINT','AIOS_Q4_MTP','AIOS_CPU_AUTO','AIOS_CPU_GUIDE','AIOS_CPU_LAYOUT_AUTO','AIOS_CPU_DOWN_COLUMNS','AIOS_CPU_CHANNEL_MODE','AIOS_CPU_MIXED_DIR','AIOS_CPU_EXPERT_MIB','AIOS_Q4_BUFFERED','AIOS_CPU_NO_PIN','AIOS_CPU_TILE_MODE','AIOS_CPU_REBALANCE','AIOS_CPU_RESIDUAL_DIR'){
    if(Test-Path "Env:$v"){Remove-Item -LiteralPath "Env:$v"}
}
$env:AIOS_CPU_WEIGHT_SHARE='all'
$env:AIOS_CPU_WAVE=8
foreach($mode in 'base','joint'){
    $env:AIOS_CPU_RESIDUAL_DIR=if($mode -ne 'q8'){'output/cpu-0037/residual'}else{$null}
    $env:AIOS_CPU_JOINT=if($mode -eq 'joint'){'1'}else{$null}
    $env:AIOS_Q4_MTP=if($mode -eq 'joint'){'output/qwen4-mtp-q8-v1'}else{$null}
    $file="$d/full-$mode-8.txt"
    if(Test-Path $file){throw 'refusing to overwrite evidence'}
    node tools/qwen4-cpu.cjs "--set=$set" 64 88 *> $file
    if($LASTEXITCODE -or (Select-String '^done=' $file).Count -ne 8){throw "$file incomplete"}
    Write-Output "completed full-$mode-8"
}
node -e "const {read,compare}=require('./$d/analyze.cjs'), load=k=>read('full-'+k,8,'../0037-cpu-waves/full.tsv'),base=load('base'),joint=load('joint');console.log(JSON.stringify({base,joint,diffs:compare(base,joint)},null,2))" > "$d/full.json"
