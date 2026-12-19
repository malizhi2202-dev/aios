$ErrorActionPreference='Stop'
$d='docs/benchmark/inference-sets/records/0036-cpu-guided'
$b='output/cpu-0036'
$set=Get-Content "$d/set.txt"
$env:AIOS_QWEN4_EXE="$b/qwen4.exe"
$env:AIOS_CPU_AUTO='1'
$env:AIOS_CPU_HEADER='1'
$env:AIOS_Q4_THREADS='8'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q8-v1'
$env:AIOS_CPU_GUIDE='output/common-cpu-v1/guide.bin'
$env:AIOS_CPU_KV='fp32'
$env:AIOS_CPU_REBALANCE=$null
$env:AIOS_Q4_BUFFERED=$null
$env:AIOS_CPU_TILE_MODE=$null
$env:AIOS_CPU_NO_PIN=$null
$env:AIOS_CPU_DRAFT_MAX='4'
$env:AIOS_CPU_ROLLING='1'
$env:AIOS_CPU_LATENCY_MS='240'
$env:AIOS_CPU_LAYOUT_AUTO=$null
$env:AIOS_CPU_DOWN_COLUMNS=$null
$env:AIOS_CPU_EXPERT_MIB=$null
if (!(Test-Path "$b/mixed/complete")) {throw 'packing incomplete'}
$lines=Get-Content -Encoding utf8 $set
$set="$d/long.tsv"
if(Test-Path $set){throw 'Use new destination'}
$lines[0] | Set-Content -Encoding utf8 $set
foreach($i in 3,24,31){
 $row=$lines[$i+1].Split([char]9)
 $row[3]='256'
 ($row -join [char]9) | Add-Content -Encoding utf8 $set
}
foreach($name in 'guided','control'){
 if ((Test-Path "$d/long-$name.txt") -or (Test-Path "$b/long-$name")){throw "Use a fresh destination for $name"}
 $env:AIOS_CPU_POLICY_DIR="$b/long-$name"
 $env:AIOS_CPU_MIXED_DIR=if($name -ne 'control'){"$b/mixed"}else{$null}
 $env:AIOS_CPU_CHANNEL_MODE=if($name -ne 'control'){$name}else{$null}
 node tools/qwen4-cpu.cjs "--set=$set" 64 88 *> "$d/long-$name.txt"
 if($LASTEXITCODE){throw "decode $name"}
 node tools/qwen4-summary.cjs $set "$d/long-$name.txt" > "$d/long-$name.json" 2> "$d/long-$name-summary.err"
 if($LASTEXITCODE){Write-Warning "Check $name-summary.err"}

 Get-Content "$d/long-$name.txt" -Tail 1
}
