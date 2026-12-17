param([string]$Run='sky-replay',[switch]$Paired)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "output/$Run").Path
$old=(Resolve-Path 'output/host-opt-20261216-a/target/release/examples/report.exe').Path
$exe=(Resolve-Path "$root/report.exe").Path
$model=(Resolve-Path 'models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf').Path
$env:AIOS_CPU_REPACK='1'
$env:AIOS_CPU_AVX2_ONLY='0'
$env:AIOS_CPU_NO_PIN='0'
$env:AIOS_CPU_FORECAST='3'
$env:AIOS_PINNED='1'
$env:AIOS_DISABLE_GRAPHS=$null
$env:AIOS_CPU_THREADS='12'
$env:AIOS_QWEN_FILE=$model
if((Get-FileHash $model).Hash -ne '3605803B982CB64AEAD44F6C1B2AE36E3ACDB41D8E46C8A94C6533BC4C67E597'){throw 'unexpected model'}
if((Get-FileHash $old).Hash -ne 'A9296824A635BD29F8ECEC630537BB9944C4BD9D26EAE2B928691AD3AA5A9886'){throw 'unexpected prior program'}
if($Paired){
 $exe=(Resolve-Path "$root/sky_pair.exe").Path
 $seq=@('paired')
 $rounds='6'
}else{
 $seq=@('original','base','adaptive','adaptive','base','original')
 $rounds='3'
 powercfg /getactivescheme | Out-File "$root/power.txt" -Encoding utf8 -NoClobber
}
$hash=(Get-FileHash $exe).Hash
for($i=0;$i -lt $seq.Count;$i++){
 $tag=$seq[$i]
 $env:HEAD_MODE=if($tag -eq 'original'){$null}elseif($Paired){'adaptive'}else{$tag}
 $name='{0:D2}-{1}' -f $i,$tag
 $log="$root/$name.log"
 if(Test-Path $log){throw 'existing evidence'}
 if((Get-FileHash $exe).Hash -ne $hash){throw 'program changed'}
 $p=[Diagnostics.Process]::new()
 $p.StartInfo.FileName=if($tag -eq 'original'){$old}else{$exe}
 $p.StartInfo.WorkingDirectory=$root
 foreach($a in @($model,'cpu','1',$rounds)){$p.StartInfo.ArgumentList.Add($a)}
 $p.StartInfo.UseShellExecute=$false
 $p.StartInfo.CreateNoWindow=$true
 $p.StartInfo.RedirectStandardOutput=$true
 $p.StartInfo.RedirectStandardError=$true
 $p.StartInfo.StandardOutputEncoding=[Text.Encoding]::UTF8
 $start=Get-Date -Format o
 [void]$p.Start()
 $stdout=$p.StandardOutput.ReadToEndAsync()
 $stderr=$p.StandardError.ReadToEndAsync()
 $peak=0L
 while(!$p.WaitForExit(250)){
   $p.Refresh()
   try {$peak=[Math]::Max($peak,$p.PeakWorkingSet64)} catch {}
 }
 $summary="START $start cpu 1 $rounds $name $( (Get-FileHash $p.StartInfo.FileName).Hash )"+[Environment]::NewLine+"END $(Get-Date -Format o) exit=$($p.ExitCode) peakWorkingSetBytes=$peak cpuSeconds=$($p.TotalProcessorTime.TotalSeconds)"
 @($summary,$stdout.Result,$stderr.Result) | Out-File -FilePath $log -NoClobber -Encoding utf8
 $summary
 if($p.ExitCode){throw "failed $name"}
 $p.Dispose()
}
