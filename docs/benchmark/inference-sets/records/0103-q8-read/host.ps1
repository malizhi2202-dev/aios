$ErrorActionPreference='Stop'
$exe=(Resolve-Path -LiteralPath 'output/aios-lab-0103/output/aios-lab/release/aios-lab.exe').Path
$end=(Get-Date).AddMinutes(30)
$last=Get-Date
$log=Join-Path $PSScriptRoot 'host.csv'
if(Test-Path -LiteralPath $log){throw 'evidence already exists'}
'pid,utc_ms,cpu_s,peak_working_bytes,working_bytes,private_bytes' | Set-Content -LiteralPath $log -Encoding ascii
while((Get-Date) -lt $end -and ((Get-Date) - $last).TotalSeconds -lt 50) {
  foreach($proc in (Get-Process -Name 'aios-lab' -ErrorAction SilentlyContinue)){
    if($proc.Path -ne $exe -or $proc.HasExited){continue}
    $last=Get-Date
    "$($proc.Id),$([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()),$($proc.CPU),$($proc.PeakWorkingSet64),$($proc.WorkingSet64),$($proc.PrivateMemorySize64)" | Add-Content -LiteralPath $log -Encoding ascii
  }
  Start-Sleep -Milliseconds 1000
}
