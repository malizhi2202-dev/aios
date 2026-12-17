$ErrorActionPreference='Stop'
$root='output/cpu-tiles'
node tools/cpu-tiles/prepare.cjs
if($LASTEXITCODE){throw 'prepare'}
$env:RUSTFLAGS='-C target-cpu=native'
$env:CARGO_TARGET_DIR="$root/target-tiles"
$env:ROUTE_MAP=$null
$env:TILE_MODE='off'
$env:FFN_PIPE='base'
$manifest="$root/tiles/Cargo.toml"
cargo build --offline --locked --release --features host --manifest-path $manifest --example paired_cpu --example transfer *> "$root/tiles-build.log"
if($LASTEXITCODE){Get-Content "$root/tiles-build.log" -Tail 42;throw 'build'}
cargo test --offline --locked --release --features host --lib --manifest-path $manifest pair_exact -- --nocapture *> "$root/paired.log"
Get-Content "$root/paired.log" -Tail 8
if($LASTEXITCODE){throw 'pair test'}
