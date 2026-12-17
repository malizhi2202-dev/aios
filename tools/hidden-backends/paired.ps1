param([string]$Run='hidden-backends-v1')
$ErrorActionPreference='Stop'
$dir=(Resolve-Path "output/$Run").Path
$model=(Resolve-Path 'models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf').Path
$set=(Resolve-Path (Get-Content "$dir/set.txt")).Path
if((Test-Path "$dir/paired-src") -or (Test-Path "$dir/cpu/paired.log")){throw 'existing evidence'}
node tools/hidden-backends/paired.cjs $Run
if($LASTEXITCODE){throw 'source'}
$env:CARGO_TARGET_DIR="$dir/paired-target"
$env:RUSTFLAGS='-C target-cpu=native'
$env:AIOS_CPU_THREADS='12'
$env:AIOS_CPU_FORECAST='3'
$env:AIOS_CPU_AVX2_ONLY='0'
$env:AIOS_CPU_NO_PIN='0'
$env:AIOS_CPU_REPACK='1'
$env:AIOS_PINNED='1'
$env:HEAD_MODE='adaptive'
Push-Location $dir
try {
 cargo build --offline --locked --release --features host --example paired --manifest-path paired-src/Cargo.toml *> paired-build.log
 if($LASTEXITCODE){Get-Content paired-build.log -Tail 26;throw 'build'}
 $p=[Diagnostics.Process]::new()
 $p.StartInfo.FileName="$dir/paired-target/release/examples/paired.exe"
 $p.StartInfo.WorkingDirectory=$dir
 foreach($a in @($model,'cpu',$set)){$p.StartInfo.ArgumentList.Add($a)}
 $p.StartInfo.UseShellExecute=$false
 $p.StartInfo.CreateNoWindow=$true
 $p.StartInfo.RedirectStandardOutput=$true
 $p.StartInfo.StandardOutputEncoding=[Text.Encoding]::UTF8
 $p.StartInfo.RedirectStandardError=$true
 $stamp=Get-Date -Format o
 $t=[Diagnostics.Stopwatch]::StartNew()
 [void]$p.Start()
 $stdout=$p.StandardOutput.ReadToEndAsync()
 $stderr=$p.StandardError.ReadToEndAsync()
 $peak=0L
 $privatePeak=0L
 while(!$p.WaitForExit(1000)){
  $p.Refresh()
  try {
   $peak=[Math]::Max($peak,$p.PeakWorkingSet64)
   $privatePeak=[Math]::Max($privatePeak,$p.PrivateMemorySize64)
  } catch {}
 }
 $t.Stop()
 $summary="RUN paired exit=$($p.ExitCode) peak=$peak privatePeak=$privatePeak wall=$($t.Elapsed.TotalSeconds) cpu=$($p.TotalProcessorTime.TotalSeconds) started=$stamp"
 $summary
 @($summary,$stdout.Result,$stderr.Result) | Out-File -Encoding utf8 -FilePath "$dir/cpu/paired.log" -NoClobber
 if($p.ExitCode){throw 'paired run failed'}
 $p.Dispose()
} finally { Pop-Location }
