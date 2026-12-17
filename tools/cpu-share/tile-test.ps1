$ErrorActionPreference='Stop'
& "$PSScriptRoot/build.ps1" -Arms tile
$root=(Resolve-Path output/cpu-share).Path
$exe="$root/target-tile/release/examples/paired_cpu.exe"
$model=(Resolve-Path models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf).Path
$env:AIOS_CPU_THREADS=12
$env:AIOS_CPU_REPACK=1
$env:AIOS_CPU_FORECAST=3
$env:AIOS_CPU_NO_PIN=$null
$env:AIOS_CPU_AVX2_ONLY=$null
$env:HEAD_MODE='adaptive'
$env:SMALL_SHARE=0
$env:MATRIX_AUDIT=1
Push-Location $root
try{
 New-Item -ItemType Directory 'tile-audit' | Out-Null
 (Get-FileHash $exe).Hash | Out-File tile-audit/binary.sha -NoClobber -Encoding utf8
 @('warm 8 8','set 48 96','set 64 96','done') | & $exe $model 2> tile-audit/tile.err | Out-File tile-audit/tile.log -NoClobber -Encoding utf8
 if($LASTEXITCODE){Get-Content tile-audit/tile.err -Tail 8;throw 'tile check'}
 Get-Content tile-audit/tile.log | Select-String '^CASE|^TILES'
}finally{Pop-Location}
