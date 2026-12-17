param([ValidateSet('probe','block','fast')][string]$Name='fast')
$ErrorActionPreference='Stop'
$env:RUSTFLAGS='-C target-cpu=native'
$env:FFN_FILE=(Resolve-Path models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf).Path
$env:AIOS_CPU_NO_PIN=$null
$env:AIOS_CPU_AVX2_ONLY=$null
$root="output/cpu-ffn"
node tools/cpu-ffn/prepare.cjs $Name
if($LASTEXITCODE){throw 'prepare'}
$env:CARGO_TARGET_DIR="$root/target-$Name"
$manifest="$root/$Name/Cargo.toml"
if($Name -eq 'fast'){
 cargo build --offline --locked --release --manifest-path $manifest --features host --example paired_cpu *> "$root/build.log"
 if($LASTEXITCODE){Get-Content "$root/build.log" -Tail 20; throw 'build'}
}else{
 $log=if($Name -eq 'probe'){'tiles'}else{'block'}
 cargo test --release --offline --locked --features host --manifest-path $manifest --lib ffn_tiles -- --ignored --nocapture --test-threads=1 *> "$root/$log.log"
 if($LASTEXITCODE){Get-Content "$root/$log.log" -Tail 20;throw 'microtest'}
}
