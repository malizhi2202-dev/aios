# Run in a fresh pwsh process from repository root. Settings are process-local.
$ErrorActionPreference='Stop'
foreach($item in (Get-ChildItem Env: | Where-Object { $_.Name -like 'AIOS_*' })){
    [Environment]::SetEnvironmentVariable($item.Name,$null,'Process')
}
$env:AIOS_LAB_PHASE_STATS='1'
$env:AIOS_LAB_MOE_STATS='1'
$env:AIOS_LAB_CORE_STATS='1'
$env:AIOS_QWEN4_EXE='output/aios-lab/release/aios-lab.exe'
$sets='docs/benchmark/inference-sets'
$driver='aios-inference-lab/q8-auto.cjs'
foreach($width in 4,2,1){
    $env:AIOS_CPU_WAVE="$width"
    $set="$sets/records/0097-q8-mtp/frames$width.tsv"
    if($width -eq 1){
        $set="$sets/0097-mtp.tsv"
        $env:AIOS_LAB_PLE_STATS='1'
    }
    $ref=Get-Content -LiteralPath "$sets/records/0097-q8-mtp/cpu$($width)_1.txt" -First 1 | ConvertFrom-Json -AsHashtable
    if($ref.args[1] -ne "--set=$set"){throw 'unexpected workload'}
    foreach($f in $ref.hashes.Keys){
        if(!$f.StartsWith('output/aios-lab/') -and (Get-FileHash -LiteralPath $f).Hash -ne $ref.hashes[$f]){throw $f}
    }
    $path=Join-Path $PSScriptRoot "direct$width.txt"
    if(Test-Path -LiteralPath $path){throw 'existing evidence'}
    $flags=@{}
    foreach($entry in (Get-ChildItem Env: | Where-Object {$_.Name -like 'AIOS_*'})){$flags[$entry.Name]=$entry.Value}
    $meta=@{args=@($driver,"--set=$set");opts=$flags;exe=(Get-FileHash -LiteralPath $env:AIOS_QWEN4_EXE).Hash;dll=(Get-FileHash -LiteralPath 'output/aios-lab/release/aios_dx12.dll').Hash}
    $meta | ConvertTo-Json -Compress | Set-Content -LiteralPath $path -Encoding utf8
    node $driver "--set=$set" *>> $path
    $code=$LASTEXITCODE
    @{status=$code} | ConvertTo-Json -Compress | Add-Content -LiteralPath $path -Encoding utf8
    if($code -ne 0){throw "failed run $width"}
    Get-Content -LiteralPath $path -First 2 | Select-Object -Last 1
}
