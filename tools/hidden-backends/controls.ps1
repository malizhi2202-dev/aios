param([string]$Run='hidden-backends-v1')
$ErrorActionPreference='Stop'
$dir=(Resolve-Path "output/$Run").Path
$model=(Resolve-Path 'models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf').Path
$env:AIOS_CPU_THREADS='12'
$env:AIOS_CPU_FORECAST='3'
$env:AIOS_CPU_AVX2_ONLY='0'
$env:AIOS_CPU_NO_PIN='0'
$env:AIOS_CPU_REPACK='1'
$env:AIOS_PINNED='1'
$env:AIOS_DISABLE_GRAPHS=$null
foreach($mode in @('tensor','packed','cpu')){
 $subdir="$dir/$mode"
 if(Test-Path "$subdir/control.log"){throw 'existing evidence'}
 & ./output/engine-next-1216/verified-target/workload.exe $model $mode (Get-Content "$dir/set.txt") 1 > "$subdir/control.log" 2> "$subdir/control.err"
 if($LASTEXITCODE){Get-Content "$subdir/control.err" -Tail 8;throw $mode}
 Write-Output "original $mode complete"
}
