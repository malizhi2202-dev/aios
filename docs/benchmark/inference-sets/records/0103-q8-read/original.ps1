# Run in a fresh shell from the repository root. No change to the caller's environment.
param([ValidateSet(1,2,3)][int]$Round=1)
$ErrorActionPreference = 'Stop'
foreach ($item in (Get-ChildItem Env: | Where-Object { $_.Name -like 'AIOS_*' })) {
    [Environment]::SetEnvironmentVariable($item.Name,$null,'Process')
}
$hist='docs/benchmark/inference-sets/records/0097-q8-mtp/cpu1_1.txt'
$ref=Get-Content -LiteralPath $hist -First 1 | ConvertFrom-Json -AsHashtable
$verified=Get-Content -LiteralPath 'docs/benchmark/records/lab-q8-restore-0097-0098/solo97/verified.json' -Raw | ConvertFrom-Json -AsHashtable
foreach ($f in $ref.hashes.Keys) {
    if($f.StartsWith('output/aios-lab/')){ $ref.hashes[$f]=$verified.bins[(Split-Path $f -Leaf)] }
    if((Get-FileHash -LiteralPath $f).Hash -ne $ref.hashes[$f]){throw $f}
}
foreach ($k in $ref.opts.Keys) {
    if($k -notin 'AIOS_CPU_WAVE','AIOS_LAB_PHASE_STATS','AIOS_LAB_MOE_STATS','AIOS_LAB_CORE_STATS' -or $ref.opts[$k] -ne '1'){throw $k}
    [Environment]::SetEnvironmentVariable($k,'1','Process')
}
$log=Join-Path $PSScriptRoot "orig1_$Round.txt"
if(Test-Path -LiteralPath $log){throw 'existing evidence'}
$tag="orig1_$Round"
$ref.tag=$tag
$ref.start=[DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
$ref | ConvertTo-Json -Depth 4 -Compress | Set-Content -LiteralPath $log -Encoding utf8
node aios-inference-lab/q8-auto.cjs --set=docs/benchmark/inference-sets/0097-mtp.tsv *>> $log
$code=$LASTEXITCODE
@{status=$code;tag=$tag;end=[DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()} | ConvertTo-Json -Compress | Add-Content -LiteralPath $log -Encoding utf8
if($code -ne 0){throw "failed run $tag"}
Get-Content -LiteralPath $log -First 2 | Select-Object -Last 1
