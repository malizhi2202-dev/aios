$ErrorActionPreference='Stop'
$env:RUSTFLAGS='-C target-cpu=native'
$root=(Resolve-Path output/cpu-ffn).Path
$env:CARGO_TARGET_DIR="$root/target-audit"
$env:AIOS_CPU_THREADS=12
$env:AIOS_CPU_FORECAST=3
$env:AIOS_CPU_REPACK=1
$env:AIOS_CPU_AVX2_ONLY=$null
$env:AIOS_CPU_NO_PIN=$null
$env:MATRIX_AUDIT=0
$env:HEAD_MODE='adaptive'
$env:SMALL_SHARE=0
$env:CHAIN=$null
$env:SMOKE=$null
$dir="$root/pairs"
node tools/cpu-ffn/audit.cjs
if($LASTEXITCODE){throw 'gen'}
New-Item -ItemType Directory $dir |Out-Null
Copy-Item -LiteralPath output/cpu-share/heads.bin,output/cpu-share/tails.bin,"$root/replay/set.tsv" -Destination $dir
$model=(Resolve-Path models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf).Path
cargo build --offline --locked --release --manifest-path "$root/audit/Cargo.toml" --features host --example paired_cpu *> "$dir/build.log"
if($LASTEXITCODE){Get-Content "$dir/build.log" -Tail 30; throw 'build'}
$exe="$env:CARGO_TARGET_DIR/release/examples/paired_cpu.exe"
(Get-FileHash $exe).Hash |Out-File "$dir/binary.sha" -NoClobber -Encoding utf8
Push-Location $dir
try{
 'warm 8 8','set 8 96','done' | & $exe $model > paired.log 2> paired.err
 if($LASTEXITCODE){Get-Content paired.err -Tail 12;throw 'paired'}
}finally{Pop-Location}
