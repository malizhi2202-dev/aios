$ErrorActionPreference='Stop'
$d='docs/benchmark/inference-sets/records/0050-accept'
$env:RUSTFLAGS='-C target-cpu=native'
$env:AIOS_CPU_TILE_MODE='matrix'
$env:AIOS_DRAFT_MAX='3'
$src='output/cache46/isolated50'
New-Item -ItemType Directory -Path "$src/examples" | Out-Null
Copy-Item aios-inference/src $src -Recurse
Copy-Item aios-inference/Cargo.lock $src
((Get-Content aios-inference/Cargo.toml -Raw) -split '\[\[example\]\]')[0] | Set-Content "$src/Cargo.toml"
$guide=Get-Content aios-inference/examples/guide.rs -Raw
$guide.Replace('let g_sec = t0.elapsed().as_secs_f64();','let g_sec = t0.elapsed().as_secs_f64(); println!("ids={gold:?}");') | Set-Content "$src/examples/guide.rs"
cargo build --offline --locked --release --features host --manifest-path "$src/Cargo.toml" --example guide 2>&1 | Tee-Object "$d/isolation-build.txt"
if($LASTEXITCODE){throw 'guide build'}
$exe="$src/target/release/examples/guide.exe"
Get-FileHash $exe | Format-List | Out-File "$d/isolation-hash.txt"
node tools/New-InferenceSet.cjs isolation51
node -e "process.stdout.write(require('./tools/cpu-tiles/prompt.cjs').encode('docs/benchmark/inference-sets/0051-isolation51.tsv'))" | Set-Content "$d/ids.tsv"
foreach($size in '06','4'){
 $model=if($size -eq '06'){'models/Qwen3-0.6B-Q4_K_M.gguf'}else{'models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf'}
 foreach($mode in 'default','0045'){
 $env:AIOS_QWEN4_PREFILL=if($mode -eq '0045'){'0045'}else{$null}
 $a=@('bench',$model,"$d/ids.tsv",'8','8')
 if($size -eq '4'){$a+='models/Qwen3-0.6B-Q4_K_M.gguf'}
 & $exe @a 2>&1 | Out-File "$d/iso-$size-$mode.txt" -Width 50000
 if($LASTEXITCODE){throw "$size $mode"}
 }
 $x=(Select-String '^ids=' "$d/iso-$size-default.txt").Line
 $y=(Select-String '^ids=' "$d/iso-$size-0045.txt").Line
 if(!$x -or $x -ne $y){throw "Mismatch $size"}
 "matched $size"
}
