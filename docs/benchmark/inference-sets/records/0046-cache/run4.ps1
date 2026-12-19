$ErrorActionPreference='Stop'
$d='docs/benchmark/inference-sets/records/0046-cache'
$env:RUSTFLAGS='-C target-cpu=native'
$env:AIOS_CPU_TILE_MODE='matrix'
$src='output/cache46/src4'
New-Item -ItemType Directory -Path "$src/examples" -Force | Out-Null
Copy-Item aios-inference/src $src -Recurse
Copy-Item aios-inference/Cargo.lock $src
((Get-Content aios-inference/Cargo.toml -Raw) -split '\[\[example\]\]')[0] | Set-Content "$src/Cargo.toml"
Copy-Item "$d/probe.rs" "$src/examples/probe.rs"
cargo build --offline --locked --release --features host --manifest-path "$src/Cargo.toml" --example probe 2>&1 | Tee-Object "$d/build.log"
if($LASTEXITCODE){throw 'build'}
Get-FileHash "$src/target/release/examples/probe.exe" | Format-List | Out-File "$d/probe-hash.txt"
node tools/New-InferenceSet.cjs cache47
node -e "process.stdout.write(require('./tools/cpu-tiles/prompt.cjs').encode('docs/benchmark/inference-sets/0047-cache47.tsv'))" | Set-Content "$d/ids.txt"
& "$src/target/release/examples/probe.exe" "$d/ids.txt" 2>&1 | Out-File "$d/4b.log" -Width 50000
if($LASTEXITCODE){throw '4B'}
