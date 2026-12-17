param([ValidatePattern('^[\w-]+$')][string]$Run='cpu-load',[string]$SetPath='')
$ErrorActionPreference='Stop'
$dir=(Resolve-Path "output/$Run").Path
$exe=(Resolve-Path "$dir/target/release/examples/load.exe").Path
$iso=(Resolve-Path "$dir/target/release/examples/isolation.exe").Path
$model=(Resolve-Path 'models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf').Path
$required=@{
 $model='3605803B982CB64AEAD44F6C1B2AE36E3ACDB41D8E46C8A94C6533BC4C67E597'
 "$dir/heads.bin"='CDAC72CFCCF1FFAE79E349664DFA6901BAE13EC9C596C7FE24E2B4D63E203DFB'
 "$dir/tails.bin"='816692F56A0F2254EC1DD459DC4EED0E536D85CEDF9649FE25B6A5C6372E3874'
}
foreach($f in $required.Keys){if((Get-FileHash $f).Hash -ne $required[$f]){throw "wrong input $f"}}
$cwd=$PWD.Path
$files=@($model,$exe,$iso,"$dir/heads.bin","$dir/tails.bin",'tools/New-InferenceSet.cjs',"$dir/prices.json","$dir/width.tsv")+(Get-ChildItem "$dir/bench-src" -Recurse -File).FullName
$files | ForEach-Object { $item=(Resolve-Path $_).Path; (Get-FileHash $item).Hash.ToLowerInvariant()+'  '+[IO.Path]::GetRelativePath($cwd,$item).Replace('\','/') } | Out-File "$dir/frozen.txt" -Encoding utf8 -NoClobber
if(!$SetPath){
 $SetPath=node tools/New-InferenceSet.cjs
 if($LASTEXITCODE){throw 'set generation'}
}
$set=(Resolve-Path $SetPath).Path
$SetPath | Out-File "$dir/set.txt" -NoClobber -Encoding utf8
"set=$SetPath"
$hash=(Get-FileHash $set).Hash
Add-Type -AssemblyName System.Windows.Forms
function Invoke-Experiment([string]$name,[string]$program,[bool]$chain,[bool]$reverse){
 $log="$dir/$name.log"
 if((Test-Path $log) -or (Get-FileHash $set).Hash -ne $hash){throw 'invalid run state'}
 $p=[Diagnostics.Process]::new()
 $s=$p.StartInfo
 $s.FileName=$program
 $s.WorkingDirectory=$dir
 $s.UseShellExecute=$false
 $s.CreateNoWindow=$true
 $s.RedirectStandardOutput=$true
 $s.RedirectStandardError=$true
 $s.StandardOutputEncoding=[Text.Encoding]::UTF8
 foreach($a in @($model,'cpu',$set)){$s.ArgumentList.Add($a)}
 foreach($k in 'SMOKE','CHAIN','REVERSE_ORDER','AIOS_CPU_NO_PIN','AIOS_CPU_AVX2_ONLY'){[void]$s.Environment.Remove($k)}
 if($chain){$s.Environment['CHAIN']='1'}
 if($reverse){$s.Environment['REVERSE_ORDER']='1'}
 $s.Environment['AIOS_CPU_REPACK']='1'
 $s.Environment['AIOS_CPU_THREADS']='12'
 $s.Environment['AIOS_CPU_FORECAST']='3'
 $s.Environment['HEAD_MODE']='adaptive'
 $start=Get-Date -Format o
 "START $start $name"
 [void]$p.Start()
 $out=$p.StandardOutput.ReadToEndAsync()
 $err=$p.StandardError.ReadToEndAsync()
 $peak=0L
 $priv=0L
 $power=[Collections.Generic.List[string]]::new()
 $power.Add('time,ac,workingSet,privateBytes,cpuSeconds')
 while(!$p.WaitForExit(1500)){
   $p.Refresh()
   if($p.HasExited){break}
   $peak=[Math]::Max($peak,$p.PeakWorkingSet64)
   $priv=[Math]::Max($priv,$p.PrivateMemorySize64)
   $power.Add("$(Get-Date -Format o),$([Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus),$($p.WorkingSet64),$($p.PrivateMemorySize64),$($p.TotalProcessorTime.TotalSeconds)")
 }
 $summary="RUN $name exit=$($p.ExitCode) peak=$peak privatePeak=$priv cpu=$($p.TotalProcessorTime.TotalSeconds) started=$start finished=$(Get-Date -Format o) set=$hash"
 $summary
 $power | Out-File "$dir/$name.csv" -NoClobber -Encoding utf8
 @($summary,$out.Result,$err.Result) | Out-File $log -NoClobber -Encoding utf8
 if($p.ExitCode){throw "error $log"}
 $p.Dispose()
}
Invoke-Experiment first $exe $false $false
Invoke-Experiment reverse $exe $false $true
Invoke-Experiment isolation-prior $iso $false $false
Invoke-Experiment isolation-chain $iso $true $false


