$ErrorActionPreference='Stop'
$d='docs/benchmark/inference-sets/records/0038-cpu-weight-share'
$b='output/cpu-0038'
$set=Get-Content "$d/set.txt"
$lines=Get-Content $set -Encoding utf8
if ($lines.Count -ne 33){throw "expected 32 questions"}
$env:AIOS_QWEN4_EXE="$b/qwen4.exe"
$env:AIOS_CPU_HEADER='0'
$env:AIOS_Q4_THREADS='8'
$env:AIOS_CPU_KV='fp32'
foreach($v in 'AIOS_Q4_MTP','AIOS_CPU_AUTO','AIOS_CPU_GUIDE','AIOS_CPU_LAYOUT_AUTO','AIOS_CPU_DOWN_COLUMNS','AIOS_CPU_CHANNEL_MODE','AIOS_CPU_MIXED_DIR','AIOS_CPU_EXPERT_MIB','AIOS_Q4_BUFFERED','AIOS_CPU_NO_PIN','AIOS_CPU_TILE_MODE','AIOS_CPU_REBALANCE','AIOS_CPU_RESIDUAL_DIR'){
    if(Test-Path "Env:$v"){Remove-Item -LiteralPath "Env:$v"}
}
foreach($width in 2,4,8){
    $env:AIOS_CPU_WAVE=$width
    $indices=switch($width){2{1..8}4{9..16}8{17..32}}
    $part="$d/w$width.tsv"
    if(Test-Path $part){throw 'refusing to overwrite set'}
    $lines[0] |Set-Content $part -Encoding utf8
    $lines[$indices]|Add-Content $part -Encoding utf8
    $modes=switch($width){2{'off','ffn','all'}4{'ffn','all','off'}8{'all','off','ffn'}}
    foreach($mode in $modes){
        $env:AIOS_CPU_WEIGHT_SHARE=$mode
        $file="$d/$mode-$width.txt"
        if(Test-Path $file){throw 'refusing to overwrite log'}
        node tools/qwen4-cpu.cjs "--set=$part" 64 88 *> $file
        if($LASTEXITCODE -or (Select-String '^done=' $file).Count -ne $indices.Count){throw "$file incomplete"}
        Write-Output "completed $mode-$width"
    }
}
