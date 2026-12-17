param([ValidateSet('tune','elastic','pick')][string]$Arm='pick')
$ErrorActionPreference='Stop'
$root=(Resolve-Path output/cpu-share).Path
$env:RUSTFLAGS='-C target-cpu=native'
$env:CARGO_TARGET_DIR="$root/target-$Arm"
$env:AIOS_CPU_THREADS=12
$env:AIOS_CPU_FORECAST=3
$env:AIOS_CPU_REPACK=1
$env:AIOS_CPU_AVX2_ONLY=$null
$env:AIOS_CPU_NO_PIN=$null
$env:SMALL_SHARE=0
$env:HEAD_MODE='adaptive'
$env:CHAIN=1
$env:MATRIX_AUDIT=1
$env:SMOKE=1
$dir="$root/verify-$Arm"
New-Item -ItemType Directory "$dir" | Out-Null
$manifest="$root/$Arm/Cargo.toml"
$model=(Resolve-Path models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf).Path
Copy-Item -LiteralPath "$root/heads.bin","$root/tails.bin" -Destination $dir
Push-Location $dir
try {
 cargo test --locked --offline --lib --features host --manifest-path $manifest *> host.log
 if($LASTEXITCODE){Get-Content host.log -Tail 20; throw 'host tests'}
 cargo test --locked --offline --no-default-features --lib --manifest-path $manifest *> core.log
 if($LASTEXITCODE){Get-Content core.log -Tail 20; throw 'core tests'}
 Get-Content host.log,core.log|Select-String 'test result'
 cargo build --locked --offline --release --features host --manifest-path $manifest --example isolation --example load *> build.log
 if($LASTEXITCODE){Get-Content build.log -Tail 20;throw 'examples'}
 foreach($name in 'isolation','load'){
  $exe="$env:CARGO_TARGET_DIR/release/examples/$name.exe"
  (Get-FileHash $exe).Hash | Out-File "$name.sha" -NoClobber -Encoding utf8
  & $exe $model cpu "$root/set.tsv" *> "$name.log"
  if($LASTEXITCODE){Get-Content "$name.log" -Tail 12;throw $name}
 }
 Get-Content isolation.log,load.log | Select-String 'cancelled_after|STRESS'
}finally{Pop-Location}
