param([ValidatePattern('^[\w-]+$')][string]$Run='sky-power',[switch]$Smoke,[switch]$QuietControl)
$ErrorActionPreference='Stop'
$dir=(Resolve-Path "output/$Run").Path
$reader="$dir/read.exe"
$model=(Resolve-Path 'models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf').Path
$exe=(Resolve-Path 'output/host-opt-20261216-a/target/release/examples/report.exe').Path
if((Get-FileHash $exe).Hash -ne 'A9296824A635BD29F8ECEC630537BB9944C4BD9D26EAE2B928691AD3AA5A9886'){throw 'wrong program'}
if((Get-FileHash $model).Hash -ne '3605803B982CB64AEAD44F6C1B2AE36E3ACDB41D8E46C8A94C6533BC4C67E597'){throw 'wrong weights'}
$tag=if($Smoke){'smoke'}elseif($QuietControl){'quiet'}else{'run'}
Get-FileHash -LiteralPath $exe,$model,$reader | Select-Object Hash,@{n='Name';e={Split-Path $_.Path -Leaf}} | ConvertTo-Csv | Out-File "$dir/$tag-hashes.csv" -NoClobber -Encoding utf8
function Start-LocalChild([string]$program,[string[]]$arguments) {
 $p=[Diagnostics.Process]::new()
 $s=$p.StartInfo
 $s.FileName=$program
 $s.WorkingDirectory=$dir
 $s.UseShellExecute=$false
 $s.CreateNoWindow=$true
 $s.RedirectStandardInput=$true
 $s.RedirectStandardOutput=$true
 $s.RedirectStandardError=$true
 $s.StandardOutputEncoding=[Text.Encoding]::UTF8
 foreach($a in $arguments){$s.ArgumentList.Add($a)}
 foreach($k in 'AIOS_CPU_AVX2_ONLY','AIOS_CPU_NO_PIN','AIOS_DISABLE_GRAPHS','HEAD_MODE'){[void]$s.Environment.Remove($k)}
 $s.Environment['AIOS_CPU_THREADS']='12'
 $s.Environment['AIOS_CPU_REPACK']='1'
 $s.Environment['AIOS_CPU_FORECAST']='3'
 $s.Environment['AIOS_PINNED']='1'
 $s.Environment['AIOS_QWEN_FILE']=$model
 [void]$p.Start()
 return $p
}
if($Smoke){$plan=@('cache');$rounds='1'}elseif($QuietControl){
 $plan=@('ramtest','base','ramtest','base','ramtest')
 $rounds='3'
}else{
 $plan=@('ramtest','cachetest','base','cache','ram','ram','cache','base','cachetest','ramtest')
 $rounds='3'
}
for($i=0;$i -lt $plan.Length;$i++){
 $mode=$plan[$i]
 $file="$dir/$tag-$i-$mode"
 if(Test-Path "$file.*"){throw "output exists $file"}
 $kib=if($mode.StartsWith('cache')){'512'}else{'131072'}
 "$(Get-Date -Format o) $i $mode"
 if($mode.EndsWith('test')){
  & $reader probe $kib | Out-File "$file.tsv" -Encoding utf8 -NoClobber
  if($LASTEXITCODE){throw 'probe failed'}
  continue
 }
 $bg=$null
 try {
  if($mode -ne 'base'){
   $bg=Start-LocalChild $reader @('load',$kib)
   $bgErr=$bg.StandardError.ReadToEndAsync()
   $ready=$bg.StandardOutput.ReadLine()
   $bgOut=$bg.StandardOutput.ReadToEndAsync()
   if($ready -notmatch '^READY\s'){throw 'worker failed'}
  }
  $start=[DateTimeOffset]::Now
  $p=Start-LocalChild $exe @($model,'cpu','1',$rounds)
  $err=$p.StandardError.ReadToEndAsync()
  $lines=[Collections.Generic.List[string]]::new()
  $lines.Add("START $($start.ToString('o')) cpu 1 $rounds $mode")
  while($null -ne ($line=$p.StandardOutput.ReadLine())){
   $end=[DateTimeOffset]::Now.ToUnixTimeMilliseconds()
   $lines.Add("AT $end")
   $lines.Add($line)
  }
  $p.WaitForExit()
  $lines.Add("END $(Get-Date -Format o) exit=$($p.ExitCode) cpuSeconds=$($p.TotalProcessorTime.TotalSeconds)")
  $lines.Add($err.Result)
  $lines | Out-File "$file.log" -Encoding utf8 -NoClobber
  if($p.ExitCode -ne 0){throw 'report failed'}
  $p.Dispose()
 } finally {
  if($bg){
   $bg.StandardInput.Close()
   $bg.WaitForExit()
   @($ready,$bgOut.Result,$bgErr.Result) | Out-File "$file.tsv" -Encoding utf8 -NoClobber
   if($bg.ExitCode -ne 0){throw 'reader failed'}
   $bg.Dispose()
  }
 }
 foreach($s in 'cpu_threads=12 small_batch_cap=8 caller_pinned=true','repacked_isa=avx512vnni cpu_forecast=3','repacked_bytes: 2545867520','gpu_rows: 0','wait_ms=0'){
  if(!$err.Result.Contains($s)){throw "missing $s"}
 }
}
Get-Date -Format o
