$ErrorActionPreference='Stop'
$root=(Resolve-Path output/cpu-route).Path
$model=(Resolve-Path models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf).Path
if((Get-FileHash $model).Hash -ne '3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597'){throw 'model'}
if(Get-Process paired_cpu,load,workload -ErrorAction Ignore){throw 'another benchmark active'}
$env:AIOS_CPU_THREADS=12
$env:AIOS_CPU_FORECAST=3
$env:AIOS_CPU_REPACK=1
$env:AIOS_CPU_AVX2_ONLY=$null
$env:AIOS_CPU_NO_PIN=$null
$env:ROUTE_MAP=$null
$env:CALIBRATE=1
$env:FFN_PIPE='base'
Push-Location $root
try {
 if(Test-Path 'calibration.tsv'){throw 'existing calibration'}
 & ./target-route/release/examples/paired_cpu.exe $model > calibration.tsv 2> calibration.err
 if($LASTEXITCODE){ Get-Content calibration.err -Tail 10;throw 'calibration'}
 Get-Content calibration.err -Tail 2
}finally{Pop-Location}
