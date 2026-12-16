# Run from the repository root. Build both workload.exe binaries before creating a fresh set.
param(
    [Parameter(Mandatory)][string]$Control,
    [Parameter(Mandatory)][string]$Candidate,
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][ValidateSet('cpu','packed','tensor')][string]$Mode,
    [Parameter(Mandatory)][string]$OutFile,
    [string]$SetPath,
    [ValidateSet('ABBA','BAAB')][string]$Order = 'ABBA',
    [ValidateRange(1,100)][int]$Rounds = 1
)
$ErrorActionPreference = 'Stop'
$control = (Resolve-Path -LiteralPath $Control).Path
$candidate = (Resolve-Path -LiteralPath $Candidate).Path
$model = (Resolve-Path -LiteralPath $Model).Path
if (Test-Path -LiteralPath $OutFile) { throw 'Use a new output file' }
if (!$SetPath) {
    $SetPath = node tools/New-InferenceSet.cjs
    if ($LASTEXITCODE) { throw 'Workload generation failed' }
}
$set = (Resolve-Path -LiteralPath $SetPath).Path
$log = $OutFile
"$mode $SetPath $order $rounds" | Out-File -Encoding utf8 -FilePath $log -NoClobber
Get-FileHash -LiteralPath $set,$control,$candidate,$model | Format-List Hash,Path | Out-File -Encoding utf8 -FilePath $log -Append
Get-ChildItem Env: | Where-Object { $_.Name -match '^(AIOS_CPU_(THREADS|REPACK|AVX2_ONLY|NO_PIN|FORECAST)|AIOS_PINNED|AIOS_DISABLE_GRAPHS|RUSTFLAGS)$' } |
    ForEach-Object { "$($_.Name)=$($_.Value)" } | Out-File -Encoding utf8 -FilePath $log -Append
$i=0
foreach($tag in $order.ToCharArray()){
    $ver = if ($tag -eq 'A') { $control } else { $candidate }
    $p=[Diagnostics.Process]::new()
    $p.StartInfo.FileName=$ver
    $p.StartInfo.Arguments="`"$model`" $mode `"$set`" $rounds"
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
    while(!$p.WaitForExit(40)){
        $p.Refresh()
        try{
            $peak=[Math]::Max($peak,$p.PeakWorkingSet64)
            $privatePeak=[Math]::Max($privatePeak,$p.PrivateMemorySize64)
        } catch {}
    }
    $t.Stop()
    $i++
    $summary="RUN $tag$i exit=$($p.ExitCode) peak=$peak privatePeak=$privatePeak wall=$($t.Elapsed.TotalSeconds) cpu=$($p.TotalProcessorTime.TotalSeconds)"
    $summary | Tee-Object -FilePath $log -Append
    @($stdout.Result,$stderr.Result) | Out-File -Encoding utf8 -FilePath $log -Append
    if($p.ExitCode -ne 0){throw "failed $tag"}
    $p.Dispose()
}
node tools/Summarize-InferenceSet.cjs $log
if ($LASTEXITCODE) { throw 'Incomplete or inconsistent outputs. See the saved log.' }
