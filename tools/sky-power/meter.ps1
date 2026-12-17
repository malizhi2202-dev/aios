param([ValidatePattern('^[\w-]+$')][string]$Run='sky-power',[ValidateRange(5,300)][int]$Seconds=180)
$ErrorActionPreference='Stop'
$dir=(Resolve-Path "output/$Run").Path
$end=(Get-Date).AddSeconds($Seconds)
$path="$dir/energy.csv"
Add-Type -AssemblyName System.Windows.Forms
$csv=[IO.StreamWriter]::new([IO.File]::Open($path,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::Read))
$csv.AutoFlush=$true
try {
 $csv.WriteLine('ms,energyPwh,meterMs,base,ac,coreMs,busySum,otherSum,clockMHz,minLimit,limitFlags,parked,interruptSum')
 while((Get-Date) -lt $end){
  $t0=[DateTimeOffset]::Now.ToUnixTimeMilliseconds()
  $r=Get-CimInstance Win32_PerfRawData_PowerMeterCounter_EnergyMeter -Filter "Name='RAPL_Package0_PKG'"
  $t1=[DateTimeOffset]::Now.ToUnixTimeMilliseconds()
  $cs=Get-CimInstance Win32_PerfFormattedData_Counters_ProcessorInformation | Where-Object {$_.Name -match '^0,\d+$'}
  $t2=[DateTimeOffset]::Now.ToUnixTimeMilliseconds()
  if(!$r.Energy -or $cs.Count -ne 32){throw 'missing energy or cores'}
  $hot=$cs | Where-Object {$_.Name -in '0,0','0,2','0,4','0,6','0,16','0,18','0,20','0,22'}
  if($hot.Count -ne 8){throw 'wrong topology'}
  $busy=($hot | Measure-Object PercentProcessorTime -Sum).Sum
  $other=($cs | Measure-Object PercentProcessorTime -Sum).Sum-$busy
  $freq=[int](($hot | Measure-Object ActualFrequency -Average).Average)
  $lim=($cs | Measure-Object PercentPerformanceLimit -Minimum).Minimum
  $flags=($cs | Measure-Object PerformanceLimitFlags -Maximum).Maximum
  $park=($cs | Measure-Object ParkingStatus -Sum).Sum
  $irq=($cs | Measure-Object PercentInterruptTime -Sum).Sum
  $ac=[Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus
  $tm=[long](($t0+$t1)/2)
  $tc=[long](($t1+$t2)/2)
  $csv.WriteLine("$tm,$($r.Energy),$($r.Time),$($r.Power_Base),$ac,$tc,$busy,$other,$freq,$lim,$flags,$park,$irq")
  Start-Sleep -Milliseconds 370
 }
} finally { $csv.Dispose() }
Get-Date -Format o
