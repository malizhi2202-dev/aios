$d='docs/benchmark/inference-sets/records/0050-accept'
$old='output/q4-stripe16-v1/qwen4.exe'
$new='output/cache46/verified/release/examples/qwen4.exe'
$env:AIOS_CPU_WEIGHTS='q4'
$env:AIOS_CPU_JOINT='1'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q4-v1'
$env:AIOS_CPU_HEADER='0'
$env:AIOS_Q4_MMAP='1'
foreach($round in 1,2){
 $order=if($round -eq 1){'frozen','0045','default'}else{'default','0045','frozen'}
 foreach($test in 'long','8','1','4','2'){
 $w=if($test -eq 'long'){1}else{[int]$test}
 $env:AIOS_CPU_WAVE="$w"
 $env:AIOS_CPU_THREADS=if($w -eq 8){'16'}elseif($w -eq 4){'12'}else{'8'}
 $set=if($test -eq 'long'){"$d/long.tsv"}else{'docs/benchmark/inference-sets/0050-accept50.tsv'}
 foreach($v in $order){
 $env:AIOS_QWEN4_EXE=if($v -eq 'frozen'){$old}else{$new}
 $env:AIOS_QWEN4_PREFILL=if($v -eq '0045'){'0045'}else{$null}
 $log="$d/r$round-$test-$v.txt"
 if(Test-Path $log){throw "preserve $log"}
 node tools/qwen4-cpu.cjs "--set=$set" 48 256 2>&1 | Out-File $log -Width 100000 -Encoding utf8
 if($LASTEXITCODE){throw $log}
 }
 }
}
