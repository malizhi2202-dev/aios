param([ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run='sky-five')
$ErrorActionPreference='Stop'
$old=(Resolve-Path 'output/host-opt-20261216-a/target/release/examples/report.exe').Path
$root=(Resolve-Path 'output/sky-replay').Path
$main=(Resolve-Path 'output/sky-main-d05af3d/report.exe').Path
$model=(Resolve-Path 'models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf').Path
$expected=@{
 $old='A9296824A635BD29F8ECEC630537BB9944C4BD9D26EAE2B928691AD3AA5A9886'
 $main='FB14F950AE0F380781DA4704EBCDD2BF038D06584A53D0A3F062BDFFFB8E188D'
 $model='3605803B982CB64AEAD44F6C1B2AE36E3ACDB41D8E46C8A94C6533BC4C67E597'
 "$root/report.exe"='486C81D07B9B678D1C74878A3936C214B9F4A86D058E97AF2E16EC61D3B63984'
 "$root/heads.bin"='CDAC72CFCCF1FFAE79E349664DFA6901BAE13EC9C596C7FE24E2B4D63E203DFB'
 "$root/tails.bin"='816692F56A0F2254EC1DD459DC4EED0E536D85CEDF9649FE25B6A5C6372E3874'
}
foreach($f in $expected.Keys){if((Get-FileHash -LiteralPath $f).Hash -ne $expected[$f]){throw "unexpected file $f"}}
$dir=(New-Item -ItemType Directory -Path "output/$Run").FullName
powercfg /getactivescheme | Out-File "$dir/power.txt" -Encoding utf8 -NoClobber
$i=0
foreach($tag in 'auto','zero','main','base','adaptive','adaptive','base','main','zero','auto','full'){
 $log=Join-Path $dir ('{0:D2}-{1}.log' -f $i,$tag)
 $mode=if($tag -in 'base','adaptive'){$tag}else{$null}
 $exe=if($mode){"$root/report.exe"}elseif($tag -eq 'main'){$main}else{$old}
 $width=if($tag -eq 'full'){'1,2,4,8'}else{'1'}
 $p=[Diagnostics.Process]::new()
 $s=$p.StartInfo
 $s.FileName=$exe
 $s.WorkingDirectory=$root
 $s.UseShellExecute=$false
 $s.CreateNoWindow=$true
 $s.RedirectStandardOutput=$true
 $s.RedirectStandardError=$true
 $s.StandardOutputEncoding=[Text.Encoding]::UTF8
 foreach($a in @($model,'cpu',$width,'3')){$s.ArgumentList.Add($a)}
 foreach($k in 'AIOS_CPU_AVX2_ONLY','AIOS_CPU_NO_PIN','AIOS_DISABLE_GRAPHS','HEAD_MODE'){[void]$s.Environment.Remove($k)}
 $s.Environment['AIOS_CPU_THREADS']='12'
 $s.Environment['AIOS_CPU_REPACK']='1'
 $s.Environment['AIOS_CPU_FORECAST']='3'
 $s.Environment['AIOS_PINNED']='1'
 $s.Environment['AIOS_QWEN_FILE']=$model
 if($tag -eq 'zero'){$s.Environment['AIOS_CPU_AVX2_ONLY']='0';$s.Environment['AIOS_CPU_NO_PIN']='0'}
 if($mode){$s.Environment['HEAD_MODE']=$mode}
 $settings=($s.Environment.Keys | Where-Object {$_ -match '^AIOS_CPU_|^HEAD_MODE$'} | Sort-Object | ForEach-Object {"$_=$($s.Environment[$_])"}) -join ' '
 $start=Get-Date -Format o
 "START $start $i $tag $settings"
 [void]$p.Start()
 $out=$p.StandardOutput.ReadToEndAsync()
 $err=$p.StandardError.ReadToEndAsync()
 $p.WaitForExit()
 $finish=Get-Date -Format o
 $rc=$p.ExitCode
 @("START $start cpu $width 3 $tag $($expected[$exe])","END $finish exit=$rc cpuSeconds=$($p.TotalProcessorTime.TotalSeconds)","ENV $settings",$out.Result,$err.Result) | Out-File $log -Encoding utf8 -NoClobber
 $p.Dispose()
 if($rc -ne 0){throw "failed $log"}
 foreach($line in 'cpu_threads=12 small_batch_cap=8 caller_pinned=true','repacked_isa=avx512vnni cpu_forecast=3','repacked_bytes: 2545867520','gpu_rows: 0','wait_ms=0'){
   if(!$err.Result.Contains($line)){throw "missing $line in $log"}
 }
 $i++
}
