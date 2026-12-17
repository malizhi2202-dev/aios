param([ValidatePattern('^[\w-]+$')][string]$Run='cpu-load')
$ErrorActionPreference='Stop'
if(!(Test-Path "output/$Run")){node tools/cpu-load/prepare.cjs $Run}
if(!(Test-Path "output/$Run/bench-src/examples/width.rs")){throw 'source verification'}
$dir=(Resolve-Path "output/$Run").Path
$env:RUSTFLAGS='-C target-cpu=native'
$env:CARGO_TARGET_DIR="$dir/target"
$env:AIOS_CPU_THREADS='12'
$env:AIOS_CPU_FORECAST='3'
$env:AIOS_CPU_NO_PIN=$null
$env:AIOS_CPU_AVX2_ONLY=$null
$env:AIOS_CPU_REPACK='1'
cargo build --locked --offline --release --features host --example width --manifest-path "$dir/bench-src/Cargo.toml" *> "$dir/width-build.log"
if($LASTEXITCODE){Get-Content "$dir/width-build.log" -Tail 24;throw 'build'}
& "$dir/target/release/examples/width.exe" models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf docs/benchmark/inference-sets/0001-ba277c18bf8d9b77.tsv 2> "$dir/width.err" | Out-File "$dir/width.tsv" -Encoding utf8 -NoClobber
if($LASTEXITCODE){Get-Content "$dir/width.err" -Tail 16;throw 'calibration'}
Get-Content "$dir/width.tsv" -Tail 2

