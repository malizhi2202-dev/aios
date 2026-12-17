param([string]$Run='hidden-heads',[string]$SetPath,[int]$Start=0)
$ErrorActionPreference='Stop'
$dir=(Resolve-Path "output/$Run").Path
$exe="$dir/bench.exe"
$hash=(Get-FileHash $exe).Hash
$heads=(Get-FileHash "$dir/heads.bin").Hash
$suffix=(Get-FileHash "$dir/suffix.bin").Hash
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
$env:AIOS_CPU_REPACK='1'
$env:AIOS_PINNED='1'
$env:AIOS_DISABLE_GRAPHS=$null
$seq=@('base','freq','ngram','linear','one','near','span','span','near','one','linear','ngram','freq','base')
Write-Output "$SetPath $hash $heads $suffix"
for($i=$Start;$i -lt $seq.Count;$i++){
 $tag=$seq[$i]
 $env:HEAD_MODE=$tag
 $name='{0:D2}-{1}' -f $i,$tag
 $log="$dir/$name.txt"
 $gpu="$dir/$name.csv"
 if((Test-Path $log) -or (Test-Path $gpu)){throw 'existing evidence'}
 if((Get-FileHash $exe).Hash -ne $hash){throw 'candidate changed'}
 if((Get-FileHash "$dir/heads.bin").Hash -ne $heads -or (Get-FileHash "$dir/suffix.bin").Hash -ne $suffix){throw "changed weights"}
 $stamp=Get-Date -Format o
 $q='--query-gpu=timestamp,name,driver_version,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm'
 nvidia-smi $q '--format=csv,nounits' | Out-File -FilePath $gpu -Encoding utf8 -NoClobber
 if($LASTEXITCODE){throw 'nvidia-smi'}
 $p=[Diagnostics.Process]::new()
 $p.StartInfo.FileName=$exe
 $p.StartInfo.WorkingDirectory=$dir
 foreach($a in @($model,'tensor',$set,'2')){$p.StartInfo.ArgumentList.Add($a)}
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
 $summary="RUN $name exit=$($p.ExitCode) peak=$peak privatePeak=$privatePeak wall=$($t.Elapsed.TotalSeconds) cpu=$($p.TotalProcessorTime.TotalSeconds) started=$stamp"
 $summary
 @($summary,$stdout.Result,$stderr.Result) | Out-File -Encoding utf8 -FilePath $log -NoClobber
 if($p.ExitCode){throw "failed $name"}
 $p.Dispose()
}
