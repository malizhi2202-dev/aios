param([ValidateSet('fresh','transfer')][string]$Stage='fresh')
$ErrorActionPreference='Stop'
$root=(Resolve-Path output/cpu-tiles).Path
if($Stage -eq 'transfer' -and !(Select-String -Quiet -Pattern 'exit=0' -Path "$root/fresh.time")){throw 'first finish 4B'}
if(Test-Path "$root/$Stage"){throw 'refusing to overwrite evidence'}
Add-Type -AssemblyName System.Windows.Forms
$start=Get-Date -Format o
$scriptFile='tools/cpu-tiles/run.cjs'
if(Get-Process -Name paired_cpu,load,workload,transfer -ErrorAction Ignore){throw 'another benchmark active'}
$node=Start-Process -FilePath node -ArgumentList @($scriptFile,$Stage) -WindowStyle Hidden -PassThru -RedirectStandardOutput "$root/$Stage.out" -RedirectStandardError "$root/$Stage.err"
$rows=[Collections.Generic.List[string]]::new()
$rows.Add('time,arm,id,cpuSeconds,rss,peak,private,ac')
while(!$node.WaitForExit(1500)){
 if(!(Test-Path "$root/$Stage/events.txt")){continue}
 foreach($line in Get-Content "$root/$Stage/events.txt" -Tail 1){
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
