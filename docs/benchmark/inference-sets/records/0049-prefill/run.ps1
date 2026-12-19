$d='docs/benchmark/inference-sets/records/0049-prefill'
$env:RUSTFLAGS='-C target-cpu=native'
cargo build --manifest-path aios-inference/Cargo.toml --locked --offline --release --features host --example qwen4 --target-dir output/cache46/verified 2>&1 | Tee-Object "$d/build.log.txt"
if($LASTEXITCODE){throw 'build'}
$old='output/q4-stripe16-v1/qwen4.exe'
$new='output/cache46/verified/release/examples/qwen4.exe'
Get-FileHash $old,$new,aios-inference/src/host/qwen4/waves/joint.rs | Format-List | Out-File "$d/hashes.txt"
node tools/New-InferenceSet.cjs prefill49
Get-Content docs/benchmark/inference-sets/0049-prefill49.tsv | ForEach-Object {if($_.StartsWith('#')){$_}else{$a=$_.Split("`t");$a[3]='8';$a -join "`t"}} | Set-Content "$d/short.tsv"
$env:AIOS_CPU_WEIGHTS='q4'
$env:AIOS_CPU_JOINT='1'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q4-v1'
$env:AIOS_CPU_WAVE='1'
$env:AIOS_CPU_THREADS='8'
$env:AIOS_CPU_HEADER='0'
foreach($v in 'frozen','0045','chunked'){
 $env:AIOS_QWEN4_EXE=if($v -eq 'frozen'){$old}else{$new}
 $env:AIOS_QWEN4_PREFILL=if($v -eq 'frozen'){$null}else{$v}
 node tools/qwen4-cpu.cjs "--set=$d/short.tsv" 8 256 2>&1 | Out-File "$d/$v.txt" -Width 50000
 if($LASTEXITCODE){throw $v}
}
