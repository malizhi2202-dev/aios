$d='docs/benchmark/inference-sets/records/0046-cache'
$env:AIOS_QWEN4_EXE='output/cache46/src4/target/release/examples/qwen4.exe'
$env:AIOS_CPU_WEIGHTS='q4'
$env:AIOS_CPU_JOINT='1'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q4-v1'
$env:AIOS_CPU_WAVE='1'
$env:AIOS_CPU_THREADS='8'
$env:AIOS_CPU_HEADER='1'
foreach($v in 'single2','map3'){
 $env:TEST_SINGLE_PREFILL=if($v -eq 'single2'){'1'}else{$null}
 $env:AIOS_Q4_MMAP=if($v -eq 'lru'){'0'}else{'1'}
 node tools/qwen4-cpu.cjs "--set=$d/short.tsv" 12 192 2>&1 | Out-File "$d/$v.log" -Encoding utf8 -Width 50000
 if($LASTEXITCODE){throw $v}
}

