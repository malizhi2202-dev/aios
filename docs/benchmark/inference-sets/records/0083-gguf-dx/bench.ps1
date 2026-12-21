param([Parameter(Mandatory)][ValidateSet('4','06')]$Size, [int]$First=0)
$ErrorActionPreference='Stop'
$engine=(Resolve-Path 'output/aios-lab/release/aios-lab.exe').Path
$model=if($Size -eq '4'){'models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf'}else{'models/Qwen3-0.6B-Q4_K_M.gguf'}
foreach ($item in (Import-Csv "$PSScriptRoot/../../../records/20261221-gguf-dx/freeze.csv")){
    if($item.Path.EndsWith('aios-lab.exe') -or $item.Path.EndsWith('aios_dx12.dll')){
        if((Get-FileHash -LiteralPath $item.Path).Hash -ne $item.Hash){throw "Program changed"}
    }
}
Get-ChildItem Env:AIOS_* | ForEach-Object {Remove-Item -LiteralPath "Env:$($_.Name)"}
$env:AIOS_LAB_TIMING='1'
$env:AIOS_CPU_TILE_MODE='matrix'
$cases=@('a1','b1','b2','a2')
for($i=$First;$i -lt $cases.Count;$i++){
    $trial=$cases[$i]
    $gpu=$trial.StartsWith('b')
    $env:AIOS_LAB_GGUF_DX12=if($gpu){'head'}else{'off'}
    foreach($load in 'short','long'){
        $tag="$Size-$trial-$load"
        $p="$PSScriptRoot/$tag"
        if(Test-Path "$p.*"){throw "Existing trial $tag"}
        $cap=if($load -eq 'short'){16}else{64}
        $params='generate',$model,$cap,'8'
        $monitor=Start-Process -WindowStyle Hidden -PassThru -FilePath nvidia-smi.exe -ArgumentList '--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu','--format=csv,noheader,nounits','-lms','500' -RedirectStandardOutput "$p.csv"
        $watch=[Diagnostics.Stopwatch]::StartNew()
        $peak=0
        $cpu=0
        $mods=@()
        try{
            $child=Start-Process -WindowStyle Hidden -PassThru -FilePath $engine -ArgumentList $params -RedirectStandardInput "$PSScriptRoot/$load.ids" -RedirectStandardOutput "$p.txt" -RedirectStandardError "$p.err.txt"
            while(!$child.WaitForExit(250)){
                try {
                    $child.Refresh()
                    $peak=[math]::Max([long]$peak,[long]$child.PeakWorkingSet64)
                    $cpu=[math]::Max([double]$cpu,$child.TotalProcessorTime.TotalSeconds)
                    if(!$mods.Count -or ($gpu -and $mods -notcontains 'aios_dx12.dll')){
                        $mods=@($child.Modules | ForEach-Object {$_.ModuleName} | Sort-Object -Unique)
                    }
                }catch{if(!$child.HasExited){throw}}
            }
            $child.WaitForExit()
            $watch.Stop()
        } finally {
            if(!$monitor.HasExited){$monitor.Kill()}
            $monitor.WaitForExit()
        }
        [ordered]@{tag=$tag;program=$engine;args=$params;pid=$child.Id;mode=$env:AIOS_LAB_GGUF_DX12;layout=$env:AIOS_CPU_TILE_MODE;timing=$env:AIOS_LAB_TIMING;exit=$child.ExitCode;wall=$watch.Elapsed.TotalSeconds;cpuSample=$cpu;peak=$peak;modules=$mods}|ConvertTo-Json -Depth 4|Set-Content -LiteralPath "$p.json" -Encoding utf8NoBOM
        if($child.ExitCode -ne 0){throw "Engine failure $tag"}
        if($gpu -and !(Select-String -Path "$p.err.txt" -Pattern '^dx6_calls=[1-9]')){throw 'No DX12 dispatch'}
        $count=if($load -eq 'short'){61}else{9}
        if((Get-Content -LiteralPath "$p.txt").Count -ne $count){throw "Incomplete $tag"}
        "$tag $($watch.Elapsed.TotalSeconds) seconds"
    }
}
