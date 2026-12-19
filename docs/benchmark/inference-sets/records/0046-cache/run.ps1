$d='docs/benchmark/inference-sets/records/0046-cache'
$env:AIOS_CPU_WEIGHTS='q4'
$env:AIOS_CPU_JOINT='1'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q4-v1'
$env:AIOS_CPU_WAVE='1'
$env:AIOS_CPU_THREADS='8'
foreach($v in 'old','new','header','header2','new2','old2'){
 $env:AIOS_QWEN4_EXE=if($v.StartsWith('old')){'output/cache46/old.exe'}else{'output/cache46/new.exe'}
 $env:AIOS_CPU_HEADER=if($v.StartsWith('header')){'1'}else{'0'}
 node tools/qwen4-cpu.cjs --set=docs/benchmark/inference-sets/0046-cache46.tsv 48 256 2>&1 | Out-File "$d/$v.log" -Encoding utf8 -Width 50000
 if($LASTEXITCODE){throw $v}
}
