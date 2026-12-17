param([ValidateSet('formal','probe','holdout','confirm')][string]$Stage='formal')
$ErrorActionPreference='Stop'
$root=(Resolve-Path output/cpu-share).Path
if(Test-Path "$root/$Stage"){throw 'refusing to overwrite evidence'}
Add-Type -AssemblyName System.Windows.Forms
$start=Get-Date -Format o
$scriptFile=if($Stage -in 'holdout','confirm'){'tools/cpu-share/final.cjs'}else{'tools/cpu-share/race.cjs'}
if($Stage -eq 'holdout'){$scriptFile='output/cpu-share/pick-run.cjs'}
$node=Start-Process -FilePath node -ArgumentList @($scriptFile,$Stage) -WindowStyle Hidden -PassThru -RedirectStandardOutput "$root/$Stage.out" -RedirectStandardError "$root/$Stage.err"
$rows=[Collections.Generic.List[string]]::new()
$rows.Add('time,arm,id,cpuSeconds,rss,peak,private,ac')
while(!$node.WaitForExit(1500)){
 if(!(Test-Path "$root/$Stage/events.txt")){continue}
 foreach($line in Get-Content "$root/$Stage/events.txt"){
  if($line -match '^start (\w+) (\d+) '){
   $p=Get-Process -Id ([int]$Matches[2]) -ErrorAction SilentlyContinue
   if($p -and !$p.HasExited){
    $rows.Add("$(Get-Date -Format o),$($Matches[1]),$($p.Id),$($p.TotalProcessorTime.TotalSeconds),$($p.WorkingSet64),$($p.PeakWorkingSet64),$($p.PrivateMemorySize64),$([Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus)")
   }
  }
 }
}
$rows | Out-File "$root/$Stage.csv" -NoClobber -Encoding utf8
"start=$start finish=$(Get-Date -Format o) exit=$($node.ExitCode)" | Tee-Object -FilePath "$root/$Stage.time"
if($node.ExitCode){Get-Content "$root/$Stage.err" -Tail 16;throw 'experiment'}
