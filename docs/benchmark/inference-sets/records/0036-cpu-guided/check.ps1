$ErrorActionPreference='Stop'
$d='docs/benchmark/inference-sets/records/0036-cpu-guided'
$b='output/cpu-0036'
$set="$d/quality.tsv"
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
node "$d/quality.cjs" --check
if($LASTEXITCODE){throw "check failed"}
foreach($name in 'fixed','guided','control'){
 if ((Test-Path "$d/check-$name.txt") -or (Test-Path "$b/check-$name")){throw "Use a fresh destination for $name"}
 $env:AIOS_CPU_POLICY_DIR="$b/check-$name"
 $env:AIOS_CPU_MIXED_DIR=if($name -ne 'control'){"$b/mixed"}else{$null}
 $env:AIOS_CPU_CHANNEL_MODE=if($name -ne 'control'){$name}else{$null}
 node tools/qwen4-cpu.cjs "--set=$set" 64 88 *> "$d/check-$name.txt"
 if($LASTEXITCODE){throw "decode $name"}
 node tools/qwen4-summary.cjs $set "$d/check-$name.txt" > "$d/check-$name.json" 2> "$d/check-$name-summary.err"
 if($LASTEXITCODE){Write-Warning "Check $name-summary.err"}

 Get-Content "$d/check-$name.txt" -Tail 1
}
node "$d/quality.cjs" > "$d/quality.json"
if($LASTEXITCODE){throw 'score error'}
