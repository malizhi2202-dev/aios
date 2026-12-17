param([ValidatePattern('^[\w-]+$')][string]$Run='cpu-chain-replay',[switch]$MeasureWidths)
$ErrorActionPreference='Stop'
if($MeasureWidths){
 & "$PSScriptRoot/width.ps1" -Run $Run
}else{
 node tools/cpu-chain/prepare.cjs $Run
 if($LASTEXITCODE){throw 'prepare source'}
 $data='docs/benchmark/inference-sets/records/0017-cpu-chain'
 Copy-Item -LiteralPath "$data/width.tsv","$data/width.err","$data/width-build.log" -Destination "output/$Run"
 Copy-Item -LiteralPath tools/cpu-chain/width.rs -Destination "output/$Run/bench-src/examples/width.rs"
}
$dir=(Resolve-Path "output/$Run").Path
node tools/cpu-chain/fit.cjs "output/$Run"
if($LASTEXITCODE){throw 'calibration'}
if(!$MeasureWidths -and ((Get-FileHash "$dir/fit.json").Hash -ne (Get-FileHash "$data/fit.json").Hash)){throw 'changed calibration'}
node tools/cpu-chain/patch.cjs $Run
if($LASTEXITCODE){throw 'patch'}
$env:CARGO_TARGET_DIR="$dir/target"
$env:RUSTFLAGS='-C target-cpu=native'
cargo build --locked --offline --release --features host --example paired --example isolation --manifest-path "$dir/bench-src/Cargo.toml" *> "$dir/build.log"
if($LASTEXITCODE){Get-Content "$dir/build.log" -Tail 30;throw 'build'}
& ./tools/hidden-heads/verify.ps1 -Run $Run
