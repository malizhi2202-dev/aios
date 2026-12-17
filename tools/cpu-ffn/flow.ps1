$ErrorActionPreference='Stop'
node tools/cpu-ffn/flow.cjs
if($LASTEXITCODE){throw 'flow preparation'}
$env:RUSTFLAGS='-C target-cpu=native'
$env:CARGO_TARGET_DIR='output/cpu-ffn/target-flow'
cargo build --offline --locked --release --manifest-path output/cpu-ffn/flow/Cargo.toml --features host --example paired_cpu *> output/cpu-ffn/flow-build.log
if($LASTEXITCODE){Get-Content output/cpu-ffn/flow-build.log -Tail 18; throw 'build'}
