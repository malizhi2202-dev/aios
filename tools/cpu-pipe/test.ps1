$ErrorActionPreference='Stop'
$root='output/cpu-pipe'
$env:RUSTFLAGS='-C target-cpu=native'
$env:CARGO_TARGET_DIR="$root/target-pipe"
$env:AIOS_CPU_AVX2_ONLY=$null
$manifest="$root/pipe/Cargo.toml"
New-Item -ItemType Directory "$root/test" |Out-Null
foreach($arm in 'cache','dynamic','stream','all','lean'){
 $env:FFN_PIPE=$arm
 cargo test --locked --offline --release --features host --lib --manifest-path $manifest pipe_exact -- --nocapture --test-threads=1 *> "$root/test/$arm.log"
 if($LASTEXITCODE){Get-Content "$root/test/$arm.log" -Tail 28;throw $arm}
 Get-Content "$root/test/$arm.log" |Select-String 'checked flags|test result'
}
