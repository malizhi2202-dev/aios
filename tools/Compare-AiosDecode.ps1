# Compare two locally built AIOS scale binaries. Each child exits before the next starts.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][string]$Reference,
    [Parameter(Mandatory)][string]$Control,
    [Parameter(Mandatory)][string]$Candidate,
    [Parameter(Mandatory)][string]$OutDir,
    [ValidateRange(0,120)][int[]]$Offsets = @(0,48,64,80,96,112,0),
    # Run a contiguous group of cold requests once per binary at each offset.
    [ValidateRange(0,128)][int]$SweepSize = 0
)
$ErrorActionPreference = 'Stop'
if ($SweepSize -gt 0) {
    foreach ($offset in $Offsets) {
        if ($offset + $SweepSize -gt 128) { throw "Sweep exceeds the 128-reference set at $offset" }
    }
}
$bins = @{control=(Resolve-Path -LiteralPath $Control).Path; candidate=(Resolve-Path -LiteralPath $Candidate).Path}
$Model = (Resolve-Path -LiteralPath $Model).Path
$Reference = (Resolve-Path -LiteralPath $Reference).Path
$gpu = (Get-Command nvidia-smi -CommandType Application).Source
if (Test-Path -LiteralPath $OutDir) { throw "Use a new output directory to preserve earlier measurements" }
$dest = (New-Item -ItemType Directory -Path $OutDir).FullName
Get-FileHash -LiteralPath @($bins.control,$bins.candidate,$Reference) | Export-Csv "$dest/hashes.csv" -NoTypeInformation
$monitor = Start-Process -FilePath $gpu -WindowStyle Hidden -PassThru -RedirectStandardOutput "$dest/gpu.csv" -ArgumentList @(
    '--query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used,utilization.gpu',
    '--format=csv,nounits','-lms','200'
)
try {
    $order = @('control','candidate')
    for ($i=0; $i -lt $Offsets.Count; $i++) {
        $offset = $Offsets[$i]
        $trials = if (!$SweepSize -and $offset -eq 0) {3} else {1}
        $count = if ($SweepSize) {$SweepSize} else {8}
        foreach ($side in $order) {
            $log = "$dest/$i-$side.log"
            $begin = Get-Date -Format o
            if ($SweepSize) {
                & $bins[$side] $Model --decode $Reference sweep-8 $SweepSize $offset *> $log
            } else {
                & $bins[$side] $Model --decode $Reference 1 $trials fp32 $offset *> $log
            }
            if ($LASTEXITCODE) { throw "Failed $log" }
            $finish = Get-Date -Format o
            $lines = Get-Content -LiteralPath $log
            $rows = @($lines | Where-Object { $_ -match '^decode=1 trial=[1-9]' })
            $complete = if ($SweepSize) {
                $lines -contains "draft_window=8 offset=$offset span=$SweepSize"
            } else {
                ($lines -contains "offset=$offset") -and ($lines -match '^finish=1 ')
            }
            if ($rows.Count -ne $trials -or !$complete) {
                throw "Unexpected benchmark output in $log"
            }
            foreach ($row in $rows) {
                $v = @{}
                foreach ($field in $row.Split(' ')) {
                    $key,$value = $field.Split('=')
                    $v[$key] = $value
                }
                if ($v.actual -ne '1' -or $v.count -ne "$count" -or $v.exact -ne "$count" -or $v.prefix -ne $v.gold -or $v.gold -ne $v.tokens -or !$v.proposed) {
                    throw "Incomplete or mismatched output in $log"
                }
                [pscustomobject]@{
                    pair=$i; offset=$offset; side=$side; trial=$v.trial
                    tokens=$v.tokens; seconds=$v.sec; tps=$v.tps; ttft50=$v.ttft50; tpot50=$v.tpot50
                    count=$v.count; proposed=$v.proposed; accepted=$v.accepted; passes=$v.passes
                    matrix_bytes=$v.matrix_bytes; tiled_bytes=$v.tiled_bytes
                    start=$begin; end=$finish
                } | Export-Csv "$dest/pairs.csv" -Append -NoTypeInformation
            }
            Write-Output "Pair $i offset $offset $side completed"
        }
        [array]::Reverse($order)
    }
} finally {
    if (!$monitor.HasExited) { $monitor.Kill(); $monitor.WaitForExit() }
    $monitor.Dispose()
}
