$ErrorActionPreference='Stop'
node tools/cpu-main-replay/prepare.cjs
if($LASTEXITCODE){throw 'source mismatch'}
$base=(Resolve-Path output/cpu-main-replay).Path
$model=(Resolve-Path models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf).Path
if((Get-FileHash $model).Hash -ne '3605803B982CB64AEAD44F6C1B2AE36E3ACDB41D8E46C8A94C6533BC4C67E597'){throw 'model'}
$env:AIOS_CPU_THREADS=12
$env:AIOS_CPU_REPACK=1
$env:AIOS_CPU_FORECAST=3
$env:AIOS_CPU_NO_PIN=$null
$env:AIOS_CPU_AVX2_ONLY=$null
$env:HEAD_MODE='adaptive'
$env:RUSTFLAGS='-C target-cpu=native'
$env:CARGO_TARGET_DIR="$base/target"
Push-Location $base
try {
 cargo build --offline --locked --release --features host --example replay --manifest-path bench-src/Cargo.toml *> build.log
 if($LASTEXITCODE){ Get-Content build.log -Tail 20; throw 'build'}
 $exe="$base/target/release/examples/replay.exe"
 (Get-FileHash $exe).Hash | Set-Content binary.txt
 $start=Get-Date -Format o
 & $exe $model cpu '1/8,2/8,4/8,8/8,8/16,48/48,64/64' 3 2> runtime.log | Out-File replay.tsv -NoClobber -Encoding utf8
 "start=$start end=$(Get-Date -Format o) exit=$LASTEXITCODE" | Tee-Object -FilePath timing.txt
 if($LASTEXITCODE){throw 'replay'}
}finally{Pop-Location}
