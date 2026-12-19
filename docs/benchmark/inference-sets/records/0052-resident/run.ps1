$d='docs/benchmark/inference-sets/records/0052-resident'
$env:AIOS_QWEN4_EXE='output/resident52/release/examples/qwen4.exe'
$env:AIOS_CPU_WEIGHTS='q4'
$env:AIOS_CPU_JOINT='1'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q4-v1'
$env:AIOS_CPU_HEADER='0'
$env:AIOS_Q4_MMAP='1'
$env:AIOS_CPU_WAVE='1'
$env:AIOS_Q4_THREADS='8'
$env:AIOS_Q4_SAMPLE_WAVES='32'
$env:AIOS_Q4_PASSES='3'
foreach($mode in 'full','q4','control'){
 $env:AIOS_Q4_PRELOAD=if($mode -eq 'control'){$null}else{$mode}
 if(Test-Path "$d/$mode.txt"){throw 'preserve original logs'}
 node tools/qwen4-cpu.cjs "--set=$d/short.tsv" 16 256 2>&1 | Out-File "$d/$mode.txt" -Width 50000
 if($LASTEXITCODE -and $mode -ne 'full'){throw $mode}
}
