$Arm='tiles'
$ErrorActionPreference='Stop'
$root=(Resolve-Path output/cpu-tiles).Path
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
$env:FFN_PIPE='base'
$env:ROUTE_MAP=$null
$env:TILE_MODE='joint'
$env:CALIBRATE=$null
$dir="$root/verify-$Arm"
New-Item -ItemType Directory "$dir" | Out-Null
$manifest="$root/$Arm/Cargo.toml"
$model=(Resolve-Path models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf).Path
Copy-Item -LiteralPath "output/cpu-tiles/heads.bin","output/cpu-tiles/tails.bin" -Destination $dir
Push-Location $dir
try {
 cargo test --locked --offline --release --lib --features host --manifest-path $manifest -- --test-threads=1 *> host.log
 if($LASTEXITCODE){Get-Content host.log -Tail 20; throw 'host tests'}
 cargo test --locked --offline --no-default-features --lib --manifest-path $manifest *> core.log
 if($LASTEXITCODE){Get-Content core.log -Tail 20; throw 'core tests'}
 Get-Content host.log,core.log|Select-String 'test result'
 cargo test --locked --offline --release --lib --features host --manifest-path $manifest transposed_16row_q4_and_q6_match_scalar_bits_exactly *> precision.log
 if($LASTEXITCODE){Get-Content precision.log -Tail 20;throw 'precision'}
 cargo build --locked --offline --release --features host --manifest-path $manifest --example isolation --example load *> build.log
 if($LASTEXITCODE){Get-Content build.log -Tail 20;throw 'examples'}
 foreach($name in 'isolation','load'){
  $exe="$env:CARGO_TARGET_DIR/release/examples/$name.exe"
  (Get-FileHash $exe).Hash | Out-File "$name.sha" -NoClobber -Encoding utf8
  & $exe $model cpu "$(Split-Path $root)/cpu-route/fresh/set.tsv" *> "$name.log"
  if($LASTEXITCODE){Get-Content "$name.log" -Tail 12;throw $name}
 }
 Get-Content isolation.log,load.log | Select-String 'cancelled_after|STRESS'
}finally{Pop-Location}
