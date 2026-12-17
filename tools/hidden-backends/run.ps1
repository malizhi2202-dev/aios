param([string]$Run='hidden-backends-v1',[string]$SetPath,[int]$Start=0,[string[]]$Modes=@('cpu','packed','tensor'),[switch]$RetryPacked3)
$ErrorActionPreference='Stop'
$dir=(Resolve-Path "output/$Run").Path
$exe="$dir/bench.exe"
$hash=(Get-FileHash $exe).Hash
$heads=(Get-FileHash "$dir/heads.bin").Hash
$tails=(Get-FileHash "$dir/tails.bin").Hash
if($RetryPacked3){$SetPath=Get-Content "$dir/set.txt";$Modes=@('packed')}
$model=(Resolve-Path 'models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf').Path
if((Get-FileHash $model).Hash -ne '3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597'){throw 'unexpected model'}
if(!$SetPath){
 if((Test-Path "$dir/set.txt") -or $Start){throw 'supply prior set'}
 $SetPath=node tools/New-InferenceSet.cjs
 if($LASTEXITCODE){throw 'generator'}
}
$set=(Resolve-Path $SetPath).Path
if(!(Test-Path "$dir/set.txt")){Set-Content "$dir/set.txt" $SetPath -Encoding utf8}
if((Resolve-Path (Get-Content "$dir/set.txt")).Path -ne $set){throw 'different set'}
$env:AIOS_CPU_THREADS='12'
$env:AIOS_CPU_FORECAST='3'
$env:AIOS_CPU_AVX2_ONLY='0'
$env:AIOS_CPU_NO_PIN='0'
$env:AIOS_CPU_REPACK='1'
$env:AIOS_PINNED='1'
$env:AIOS_DISABLE_GRAPHS=$null
$seq=@('base','adaptive','adaptive','base')
Write-Output "$SetPath $hash $heads $tails"
foreach($mode in $Modes){
$subdir="$dir/$mode"
if($RetryPacked3){$subdir="$dir/packed3";$seq=@('base','cap3','cap3','base')}
if(!(Test-Path $subdir)){New-Item -ItemType Directory -Path $subdir | Out-Null}
for($i=$Start;$i -lt $seq.Count;$i++){
 $tag=$seq[$i]
 if((Test-Path "$subdir/$('{0:D2}-{1}' -f $i,$tag).txt")){throw 'existing log'}
 $env:HEAD_MODE=$tag
 $name='{0:D2}-{1}' -f $i,$tag
 $log="$subdir/$name.txt"
 $gpu="$subdir/$name.csv"
 if((Test-Path $log) -or (Test-Path $gpu)){throw 'existing evidence'}
 if((Get-FileHash $exe).Hash -ne $hash){throw 'candidate changed'}
 if((Get-FileHash "$dir/heads.bin").Hash -ne $heads -or (Get-FileHash "$dir/tails.bin").Hash -ne $tails){throw "changed weights"}
 $stamp=Get-Date -Format o
 $q='--query-gpu=timestamp,name,driver_version,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm'
 nvidia-smi $q '--format=csv,nounits' | Out-File -FilePath $gpu -Encoding utf8 -NoClobber
 if($LASTEXITCODE){throw 'nvidia-smi'}
 $p=[Diagnostics.Process]::new()
 $p.StartInfo.FileName=$exe
 $p.StartInfo.WorkingDirectory=$dir
 foreach($a in @($model,$mode,$set,'2')){$p.StartInfo.ArgumentList.Add($a)}
 $p.StartInfo.UseShellExecute=$false
 $p.StartInfo.CreateNoWindow=$true
 $p.StartInfo.RedirectStandardOutput=$true
 $p.StartInfo.StandardOutputEncoding=[Text.Encoding]::UTF8
 $p.StartInfo.RedirectStandardError=$true
 $t=[Diagnostics.Stopwatch]::StartNew()
 [void]$p.Start()
 $stdout=$p.StandardOutput.ReadToEndAsync()
 $stderr=$p.StandardError.ReadToEndAsync()
 $peak=0L
 $privatePeak=0L
 $poll=750
 while(!$p.WaitForExit(50)){
  $p.Refresh()
  try {
   $peak=[Math]::Max($peak,$p.PeakWorkingSet64)
   $privatePeak=[Math]::Max($privatePeak,$p.PrivateMemorySize64)
  } catch {}
  if($t.ElapsedMilliseconds -ge $poll){
   nvidia-smi $q '--format=csv,noheader,nounits' | Add-Content -LiteralPath $gpu -Encoding utf8
   $poll=$t.ElapsedMilliseconds+750
  }
 }
 $t.Stop()
 $summary="RUN $name mode=$mode exit=$($p.ExitCode) peak=$peak privatePeak=$privatePeak wall=$($t.Elapsed.TotalSeconds) cpu=$($p.TotalProcessorTime.TotalSeconds) started=$stamp"
 Write-Output "$mode $summary"
 @($summary,$stdout.Result,$stderr.Result) | Out-File -Encoding utf8 -FilePath $log -NoClobber
 if($p.ExitCode){throw "failed $name"}
 $p.Dispose()
}
}
