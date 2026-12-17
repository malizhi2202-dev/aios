$ErrorActionPreference='Stop'
$root='output/cpu-route'
node tools/cpu-route/prepare.cjs
if($LASTEXITCODE){throw 'prepare'}
$env:RUSTFLAGS='-C target-cpu=native'
$env:CARGO_TARGET_DIR="$root/target-route"
cargo build --offline --locked --release --features host --manifest-path "$root/route/Cargo.toml" --example paired_cpu *> "$root/route-build.log"
if($LASTEXITCODE){Get-Content "$root/route-build.log" -Tail 40;throw 'build'}
