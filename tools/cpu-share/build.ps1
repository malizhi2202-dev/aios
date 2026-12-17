param([string[]]$Arms=@('main','dev'))
$ErrorActionPreference='Stop'
if(!(Test-Path output/cpu-share)){
 node tools/cpu-share/prepare.cjs
 if($LASTEXITCODE){throw 'sources'}
}
$root=(Resolve-Path output/cpu-share).Path
$env:RUSTFLAGS='-C target-cpu=native'
foreach($arm in $Arms){
 $env:CARGO_TARGET_DIR="$root/target-$arm"
 cargo build --offline --locked --release --features host --example paired_cpu --manifest-path "$root/$arm/Cargo.toml" *> "$root/$arm-build.log"
 if($LASTEXITCODE){Get-Content "$root/$arm-build.log" -Tail 35;throw 'build'}
}
