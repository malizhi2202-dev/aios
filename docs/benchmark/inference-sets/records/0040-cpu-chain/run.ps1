param([string[]]$Cases=@('base-1','both-1','both-2','base-2','base-4','both-4','both-8','base-8'),[switch]$Repeat,[ValidateSet("new","qa","full")] [string]$SetKind="new")
$ErrorActionPreference='Stop'
$d='docs/benchmark/inference-sets/records/0040-cpu-chain'
$b='output/cpu-0040'
$set=Get-Content "$d/set.txt"
$lines=Get-Content $set -Encoding utf8
if ($lines.Count -ne 33){throw "expected 32 questions"}
$env:AIOS_QWEN4_EXE="$b/qwen4.exe"
$env:AIOS_CPU_HEADER='0'
$env:AIOS_Q4_THREADS='8'
$env:AIOS_CPU_KV='fp32'
foreach($v in 'AIOS_CPU_JOINT','AIOS_Q4_MTP','AIOS_CPU_AUTO','AIOS_CPU_GUIDE','AIOS_CPU_LAYOUT_AUTO','AIOS_CPU_DOWN_COLUMNS','AIOS_CPU_CHANNEL_MODE','AIOS_CPU_MIXED_DIR','AIOS_CPU_EXPERT_MIB','AIOS_Q4_BUFFERED','AIOS_CPU_NO_PIN','AIOS_CPU_TILE_MODE','AIOS_CPU_REBALANCE','AIOS_CPU_RESIDUAL_DIR'){
    if(Test-Path "Env:$v"){Remove-Item -LiteralPath "Env:$v"}
}
$env:AIOS_CPU_WEIGHT_SHARE='all'
foreach($case in $Cases){
    $mode,$width=$case.Split('-')
    if($mode -notin 'base','both','cache','depth' -or $width -notin '1','2','4','8'){throw 'invalid case'}
    $env:AIOS_CPU_WAVE=$width
    $env:AIOS_CPU_RESIDUAL_DIR='output/cpu-0037/residual'
    $env:AIOS_CPU_JOINT='1'
    $env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
    $env:AIOS_CPU_CORRECTION_CACHE=if($mode -in 'both','cache'){'1'}else{'0'}
    $env:AIOS_CPU_WAVE_DEPTH=if($mode -in 'both','depth'){'4'}else{'1'}
    $indices=switch($width){1{1..8}2{9..16}4{17..24}8{25..32}}
    $part="$d/w$width.tsv"
    if(!(Test-Path $part)){
        $lines[0]|Set-Content $part -Encoding utf8
        $lines[$indices]|Add-Content $part -Encoding utf8
    }
    if(((Get-Content $part -Encoding utf8) -join "`n") -cne ((@($lines[0])+$lines[$indices]) -join "`n")){throw 'input changed'}
    $file=if($Repeat){"$d/repeat-$case.txt"}else{"$d/$case.txt"}
    $count=8
    if($SetKind -ne 'new'){
        if($width -ne 8 -or $Repeat){throw 'invalid regression'}
        $file="$d/$SetKind-$case.txt"
        if($SetKind -eq 'qa'){
            $part='docs/benchmark/inference-sets/0037-wave37.tsv'
            $count=32
        }else{$part='docs/benchmark/inference-sets/records/0037-cpu-waves/full.tsv'}
    }
    if(Test-Path $file){throw 'refusing to overwrite evidence'}
    node tools/qwen4-cpu.cjs "--set=$part" 64 88 *> $file
    if($LASTEXITCODE -or (Select-String '^done=' $file).Count -ne $count){throw "$file incomplete"}
    Write-Output "completed $case"
}
