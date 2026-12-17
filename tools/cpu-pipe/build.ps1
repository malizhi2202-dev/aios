param([ValidateSet('base','pipe')][string]$Part='base')
$ErrorActionPreference='Stop'
$env:RUSTFLAGS='-C target-cpu=native'
$root='output/cpu-pipe'
if($Part -eq 'base'){
 node tools/cpu-pipe/prepare.cjs
 $list=@('main','flow')
}else{
 node tools/cpu-pipe/patch.cjs
 $list=@('pipe')
}
if($LASTEXITCODE){throw 'source generation'}
foreach($k in $list){
 $env:CARGO_TARGET_DIR="$root/target-$k"
 cargo build --locked --offline --release --features host --manifest-path "$root/$k/Cargo.toml" --example paired_cpu *> "$root/$k-build.log"
 if($LASTEXITCODE){Get-Content "$root/$k-build.log" -Tail 35;throw 'build'}
}
