$d='docs/benchmark/inference-sets/records/0053-resident'
$env:AIOS_QWEN4_EXE='output/resident52/release/examples/qwen4.exe'
$env:AIOS_CPU_WEIGHTS='q4'
$env:AIOS_CPU_JOINT='1'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q4-v1'
$env:AIOS_CPU_HEADER='0'
$env:AIOS_Q4_MMAP='1'
$env:AIOS_Q4_PASSES='3'
$env:AIOS_Q4_PRELOAD='q4'
foreach($w in 2,4,8,1){
 $env:AIOS_CPU_WAVE="$w"
 $env:AIOS_Q4_THREADS=if($w -eq 8){'16'}elseif($w -eq 4){'12'}else{'8'}
 $env:AIOS_Q4_SAMPLE_WAVES="$([int](32/$w))"
 if(Test-Path "$d/w$w.txt"){throw "preserve w$w"}
 node tools/qwen4-cpu.cjs "--set=$d/short.tsv" 16 256 2>&1 | Out-File "$d/w$w.txt" -Width 50000
 if($LASTEXITCODE){throw "w$w"}
}
