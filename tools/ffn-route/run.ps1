param([string]$Run="ffn-route",[string]$SetPath,[int]$Start=0)
$ErrorActionPreference="Stop"
$dir=(Resolve-Path "output/$Run").Path
$model=(Resolve-Path "models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf").Path
$frozen=Get-FileHash "$dir/bench.exe","$dir/plan.bin"
if(!$SetPath){
 if(Test-Path "$dir/set.txt"){throw "supply the original set explicitly"}
 $SetPath=node tools/New-InferenceSet.cjs
 if($LASTEXITCODE){throw "generator failed"}
}
$set=(Resolve-Path $SetPath).Path
if(!(Test-Path "$dir/set.txt")){Set-Content "$dir/set.txt" $SetPath -Encoding utf8}
if((Resolve-Path (Get-Content "$dir/set.txt")).Path -ne $set){throw 'different set'}
$env:AIOS_CPU_THREADS='12'
$env:AIOS_CPU_FORECAST='3'
$env:AIOS_CPU_REPACK='1'
$env:AIOS_CPU_AVX2_ONLY='0'
$env:AIOS_CPU_NO_PIN='0'
$env:AIOS_PINNED='1'
$seq=@('base','route','route','base','route','base','base','route','audit')
Write-Output $SetPath
for($i=$Start;$i -lt $seq.Count;$i++){
 $mode=$seq[$i]
 $label='{0:D2}-{1}' -f $i,$mode
 $log="$dir/$label.txt"
 if(Test-Path $log){throw "existing evidence $label"}
 $env:FFN_ROUTE=$mode
 $stamp=Get-Date -Format o
 $now=Get-FileHash "$dir/bench.exe","$dir/plan.bin"
 if(($now.Hash -join ',') -ne ($frozen.Hash -join ',')){throw 'candidate changed'}
 $p=[Diagnostics.Process]::new()
 $p.StartInfo.FileName="$dir/bench.exe"
 $p.StartInfo.Arguments="`"$model`" cpu `"$set`" 1"
 $p.StartInfo.WorkingDirectory=$dir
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
 while(!$p.WaitForExit(50)){
  $p.Refresh()
  try{
   $peak=[Math]::Max($peak,$p.PeakWorkingSet64)
   $privatePeak=[Math]::Max($privatePeak,$p.PrivateMemorySize64)
  }catch{}
 }
 $t.Stop()
 $summary="RUN $label exit=$($p.ExitCode) peak=$peak privatePeak=$privatePeak wall=$($t.Elapsed.TotalSeconds) cpu=$($p.TotalProcessorTime.TotalSeconds) started=$stamp"
 $summary
 @($summary,$stdout.Result,$stderr.Result) | Out-File -Encoding utf8 -FilePath $log -NoClobber
 if($p.ExitCode -ne 0){throw "failed $label"}
 $p.Dispose()
}
