$ErrorActionPreference='Stop'
$d='docs/benchmark/inference-sets/records/0046-cache'
$src='output/cache46/src4'
$env:RUSTFLAGS='-C target-cpu=native'
Copy-Item aios-inference/examples/qwen4/main.rs "$src/examples/qwen4.rs"
$j="$src/src/host/qwen4/waves/joint.rs"
$s=Get-Content $j -Raw
$before='let per_lane_cap = (max_extra_total / n_lanes).min(4);'
if(!$s.Contains($before)){throw 'missing control'}
$s.Replace($before,'let per_lane_cap = if std::env::var_os("TEST_SINGLE_PREFILL").is_some() { 0 } else { (max_extra_total / n_lanes).min(4) };') | Set-Content $j
cargo build --offline --locked --release --features host --manifest-path "$src/Cargo.toml" --example qwen4 2>&1 | Tee-Object "$d/build8.log"
if($LASTEXITCODE){throw 'build'}
$env:AIOS_QWEN4_EXE="$src/target/release/examples/qwen4.exe"
Get-FileHash $env:AIOS_QWEN4_EXE | Format-List | Out-File "$d/hash8.txt"
node tools/New-InferenceSet.cjs cache48
Get-Content docs/benchmark/inference-sets/0048-cache48.tsv | ForEach-Object {if($_.StartsWith('#')){$_}else{$a=$_.Split("`t");$a[3]='12';$a -join "`t"}} | Set-Content "$d/short.tsv"
$env:AIOS_CPU_WEIGHTS='q4'
$env:AIOS_CPU_JOINT='1'
$env:AIOS_Q4_MTP='output/qwen4-mtp-q4-v1'
$env:AIOS_CPU_WAVE='1'
$env:AIOS_CPU_THREADS='8'
$env:AIOS_CPU_HEADER='1'
foreach($v in 'map','single','lru','map2'){
 $env:TEST_SINGLE_PREFILL=if($v -eq 'single'){'1'}else{$null}
 $env:AIOS_Q4_MMAP=if($v -eq 'lru'){'0'}else{'1'}
 node tools/qwen4-cpu.cjs "--set=$d/short.tsv" 12 192 2>&1 | Out-File "$d/$v.log" -Encoding utf8 -Width 50000
 if($LASTEXITCODE){throw $v}
}
