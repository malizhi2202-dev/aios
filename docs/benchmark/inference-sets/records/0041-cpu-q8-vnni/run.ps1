param(
    [string[]]$Cases=@('base-1','q16-1','q16-2','base-2','base-4','q16-4','q16-8','base-8'),
    [switch]$Repeat,
    [ValidateSet("new","qa","full")] [string]$SetKind="new",
    [string]$Tag="",
    [string]$Exe="output/cpu-0041/qwen4.exe"
)
$ErrorActionPreference='Stop'
$d='docs/benchmark/inference-sets/records/0041-cpu-q8-vnni'
$set=Get-Content "$d/set.txt"
$lines=Get-Content $set -Encoding utf8
if ($lines.Count -ne 33){throw "expected 32 questions"}
$env:AIOS_QWEN4_EXE=$Exe
$env:AIOS_CPU_HEADER='0'
$env:AIOS_Q4_THREADS='8'
$env:AIOS_CPU_KV='fp32'
foreach($v in 'AIOS_CPU_JOINT','AIOS_Q4_MTP','AIOS_CPU_AUTO','AIOS_CPU_GUIDE','AIOS_CPU_LAYOUT_AUTO','AIOS_CPU_DOWN_COLUMNS','AIOS_CPU_CHANNEL_MODE','AIOS_CPU_MIXED_DIR','AIOS_CPU_EXPERT_MIB','AIOS_Q4_BUFFERED','AIOS_CPU_NO_PIN','AIOS_CPU_TILE_MODE','AIOS_CPU_REBALANCE','AIOS_CPU_RESIDUAL_DIR','AIOS_CPU_CORRECTION_CACHE','AIOS_CPU_Q8_VNNI','AIOS_CPU_WAVE_DEPTH'){
    if(Test-Path "Env:$v"){Remove-Item -LiteralPath "Env:$v"}
}
$env:AIOS_CPU_WEIGHT_SHARE='all'
foreach($case in $Cases){
    $mode,$width=$case.Split('-')
    if($mode -notin 'base','q16','q8','q16d1' -or $width -notin '1','2','4','8'){throw "invalid case $case"}
    $env:AIOS_CPU_WAVE=$width
    $env:AIOS_CPU_JOINT='1'
    $env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
    $env:AIOS_CPU_Q8_VNNI=switch($mode){'base'{'off'}'q16'{'q16'}'q16d1'{'q16'}'q8'{'q8'}}
    $env:AIOS_CPU_WAVE_DEPTH=switch($mode){'base'{'1'}'q16d1'{'1'}default{'auto'}}
    $indices=switch($width){1{1..8}2{9..16}4{17..24}8{25..32}}
    $part="$d/w$width.tsv"
    if(!(Test-Path $part)){
        $lines[0]|Set-Content $part -Encoding utf8
        $lines[$indices]|Add-Content $part -Encoding utf8
    }
    if(((Get-Content $part -Encoding utf8) -join "`n") -cne ((@($lines[0])+$lines[$indices]) -join "`n")){throw 'input changed'}
    $prefix = if($Tag){"$Tag-"}else{""}
    $file=if($Repeat){"$d/${prefix}repeat-$case.txt"}else{"$d/$prefix$case.txt"}
    $count=8
    if($SetKind -ne 'new'){
        if($width -ne 8 -or $Repeat){throw 'invalid regression'}
        $file="$d/${prefix}$SetKind-$case.txt"
        if($SetKind -eq 'qa'){
            $part='docs/benchmark/inference-sets/0037-wave37.tsv'
            $count=32
        }else{$part='docs/benchmark/inference-sets/records/0037-cpu-waves/full.tsv'}
    }
    if(Test-Path $file){throw "refusing to overwrite evidence $file"}
    node tools/qwen4-cpu.cjs "--set=$part" 64 88 *> $file
    if($LASTEXITCODE -or (Select-String '^done=' $file).Count -ne $count){throw "$file incomplete"}
    Write-Output "completed $case ($SetKind repeat=$Repeat)"
}
