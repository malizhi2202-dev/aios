param([ValidatePattern('^[\w-]+$')][string]$Run='cpu-load-high',[string]$SetPath='')
$ErrorActionPreference='Stop'
node tools/cpu-load/high.cjs $Run
if($LASTEXITCODE){throw 'high plan preparation'}
$dir=(Resolve-Path "output/$Run").Path
$env:CARGO_TARGET_DIR="$dir/target"
$env:RUSTFLAGS='-C target-cpu=native'
cargo build --locked --offline --release --features host --example load --example isolation --manifest-path "$dir/bench-src/Cargo.toml" *> "$dir/build.log"
if($LASTEXITCODE){Get-Content "$dir/build.log" -Tail 35;throw 'high build'}
& ./tools/hidden-heads/verify.ps1 -Run $Run
& "$PSScriptRoot/run.ps1" -Run $Run -SetPath $SetPath
