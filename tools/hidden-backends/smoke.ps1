param([string]$Run='hidden-backends')
$ErrorActionPreference='Stop'
$dir=(Resolve-Path "output/$Run").Path
$set=(Resolve-Path 'docs/benchmark/inference-sets/0013-4b2bde29a20ec4e2.tsv').Path
$model=(Resolve-Path 'models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf').Path
$env:AIOS_CPU_THREADS='12'
$env:AIOS_CPU_FORECAST='3'
$env:AIOS_CPU_REPACK='1'
$env:AIOS_PINNED='1'
$env:AIOS_DISABLE_GRAPHS=$null
$env:HEAD_MODE='adaptive'
Push-Location $dir
try {
 foreach($mode in @('packed','cpu','tensor')){
   if(Test-Path "smoke-$mode.log"){throw 'existing evidence'}
   & ./bench.exe $model $mode $set 1 > "smoke-$mode.log" 2> "smoke-$mode.err"
   if($LASTEXITCODE){Get-Content "smoke-$mode.err" -Tail 10; throw $mode}
   Get-Content "smoke-$mode.err" -Tail 6
   Write-Output "$mode complete"
 }
} finally {Pop-Location}
