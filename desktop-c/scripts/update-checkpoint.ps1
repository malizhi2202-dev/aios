[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $Subitem,
    [Parameter(Mandatory)] [ValidateSet('PASS','FAIL','NOT RUN','IN PROGRESS','BLOCKED')] [string] $Status,
    [Parameter(Mandatory)] [string] $Evidence,
    [Parameter(Mandatory)] [string] $Hashes,
    [Parameter(Mandatory)] [string] $Coverage,
    [Parameter(Mandatory)] [string] $Next,
    [string] $CheckpointPath,
    [switch] $AllowMissing
)

$ErrorActionPreference = 'Stop'
$workspaceRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if (-not $CheckpointPath) { $CheckpointPath = Join-Path $workspaceRoot 'AIOS-CHECKPOINT.md' }
$checkpoint = [IO.Path]::GetFullPath($CheckpointPath)
$relative = [IO.Path]::GetRelativePath($workspaceRoot,$checkpoint)
if ([IO.Path]::IsPathRooted($relative) -or $relative -eq '..' -or $relative.StartsWith('..' + [IO.Path]::DirectorySeparatorChar)) {
    throw 'Checkpoint must remain inside the AIOS workspace.'
}
if ([IO.Path]::GetFileName($checkpoint) -notin @('AIOS-CHECKPOINT.md','checkpoint-fixture.md')) {
    throw 'Unexpected checkpoint file name.'
}
if (-not (Test-Path -LiteralPath $checkpoint -PathType Leaf)) { throw "Checkpoint not found: $checkpoint" }

function Clean-Field([string] $Value) {
    $cleaned = ($Value -replace '[\r\n]+',' ') -replace '\|','/'
    $cleaned.Trim()
}

$subitemText = Clean-Field $Subitem
$statusText = Clean-Field $Status
$evidenceText = Clean-Field $Evidence
$hashText = Clean-Field $Hashes
$coverageText = Clean-Field $Coverage
$nextText = Clean-Field $Next
$row = "| M3.3-NATIVE-WORKBENCH | $statusText | Last sub-item $subitemText. Evidence: $evidenceText. SHA-256: $hashText. Coverage/boundary: $coverageText. Next: $nextText. |"

$content = [IO.File]::ReadAllText($checkpoint)
$lines = [Collections.Generic.List[string]]::new()
$lines.AddRange([string[]]($content -split "`r?`n"))
$indexes = @()
for ($i = 0; $i -lt $lines.Count; $i++) {
    if ($lines[$i].StartsWith('| M3.3-NATIVE-WORKBENCH |')) { $indexes += $i }
}

if ($indexes.Count -eq 1) {
    $lines[$indexes[0]] = $row
} elseif ($indexes.Count -gt 1) {
    throw "Expected exactly one M3.3 checkpoint row, found $($indexes.Count)."
} elseif (-not $AllowMissing) {
    throw 'Expected exactly one M3.3 checkpoint row, found 0.'
} else {
    $anchors = @()
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i].StartsWith('| M3.2-OVERALL-ACCEPTANCE |')) { $anchors += $i }
    }
    if ($anchors.Count -ne 1) { throw "Expected exactly one M3.2 insertion anchor, found $($anchors.Count)." }
    $lines.Insert($anchors[0] + 1,$row)
}

$lineEnding = if ($content.Contains("`r`n")) { "`r`n" } else { "`n" }
$newText = $lines -join $lineEnding
$parent = Split-Path -Parent $checkpoint
$temp = Join-Path $parent ('.' + [IO.Path]::GetFileNameWithoutExtension($checkpoint) + '.' + [Guid]::NewGuid().ToString('N') + '.tmp')
$backup = $checkpoint + '.bak.m33.' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff') + '.' + [Guid]::NewGuid().ToString('N').Substring(0,8)
$utf8NoBom = [Text.UTF8Encoding]::new($false)

try {
    [IO.File]::WriteAllText($temp,$newText,$utf8NoBom)
    if ([IO.File]::ReadAllText($temp) -cne $newText) { throw 'Temporary checkpoint content did not verify.' }
    [IO.File]::Replace($temp,$checkpoint,$backup,$true)
} finally {
    if (Test-Path -LiteralPath $temp -PathType Leaf) { Remove-Item -LiteralPath $temp -Force }
}

[PSCustomObject]@{
    Checkpoint = $checkpoint
    Backup = $backup
    Sha256 = (Get-FileHash -LiteralPath $checkpoint -Algorithm SHA256).Hash
    Row = $row
}
