param([ValidatePattern('^[\w-]+$')][string]$Run='cpu-load')
$ErrorActionPreference='Stop'
$dir=(Resolve-Path "output/$Run").Path
node tools/cpu-load/patch.cjs $Run
if($LASTEXITCODE){throw 'patch'}
$env:CARGO_TARGET_DIR="$dir/target"
$env:RUSTFLAGS='-C target-cpu=native'
cargo build --locked --offline --release --features host --example load --example isolation --manifest-path "$dir/bench-src/Cargo.toml" *> "$dir/build.log"
if($LASTEXITCODE){Get-Content "$dir/build.log" -Tail 35;throw 'build'}
& ./tools/hidden-heads/verify.ps1 -Run $Run
