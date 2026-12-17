param([string]$Run='hidden-backends-v1')
$ErrorActionPreference='Stop'
$dir=(Resolve-Path "output/$Run").Path
$set=(Resolve-Path (Get-Content "$dir/set.txt")).Path
$model=(Resolve-Path 'models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf').Path
$env:CARGO_TARGET_DIR="$dir/target"
$env:RUSTFLAGS='-C target-cpu=native'
$env:AIOS_CPU_THREADS='12'
$env:AIOS_CPU_FORECAST='3'
$env:AIOS_CPU_REPACK='1'
$env:AIOS_PINNED='1'
$env:AIOS_DISABLE_GRAPHS=$null
if(Test-Path "$dir/check-src"){throw 'existing test source'}
Copy-Item -LiteralPath "$dir/bench-src" -Destination "$dir/check-src" -Recurse
Copy-Item -LiteralPath "$PSScriptRoot/isolation.rs" -Destination "$dir/check-src/examples/isolation.rs"
Push-Location $dir
try {
 cargo build --offline --locked --release --features host --example isolation --manifest-path check-src/Cargo.toml *> isolation-build.log
 if($LASTEXITCODE){Get-Content isolation-build.log -Tail 25;throw 'isolation build'}
 foreach($mode in @('cpu','packed','tensor')){
   foreach($tag in @('base','adaptive')){
     $env:HEAD_MODE=$tag
     & ./target/release/examples/isolation.exe $model $mode $set > "$mode/isolation-$tag.log" 2> "$mode/isolation-$tag.err"
     if($LASTEXITCODE){Get-Content "$mode/isolation-$tag.err" -Tail 10;throw $mode}
     Get-Content "$mode/isolation-$tag.log" -Head 1
   }
   $a=Get-Content "$mode/isolation-base.log" -Last 1
   $b=Get-Content "$mode/isolation-adaptive.log" -Last 1
   if($a -ne $b){throw "ID mismatch in $mode"}
 }
} finally {Pop-Location}
