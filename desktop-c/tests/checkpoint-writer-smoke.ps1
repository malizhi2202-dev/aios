$ErrorActionPreference = 'Stop'

$stageRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$workspaceRoot = (Resolve-Path (Join-Path $stageRoot '..')).Path
$writer = Join-Path $stageRoot 'scripts\update-checkpoint.ps1'
$fixtureRoot = Join-Path $stageRoot ('dist\checkpoint-fixtures\run-' + [Guid]::NewGuid().ToString('N'))
if (-not (Test-Path -LiteralPath $writer -PathType Leaf)) {
    throw 'RED: expected M33 checkpoint updater is missing.'
}
New-Item -ItemType Directory -Path $fixtureRoot -Force | Out-Null

function Assert([bool] $Condition, [string] $Message) {
    if (-not $Condition) { throw $Message }
}

function New-Fixture([string] $Name, [string] $Text) {
    $directory = Join-Path $fixtureRoot $Name
    New-Item -ItemType Directory -Path $directory -Force | Out-Null
    $path = Join-Path $directory 'checkpoint-fixture.md'
    [IO.File]::WriteAllText($path,$Text,[Text.UTF8Encoding]::new($false))
    return $path
}

function Invoke-Updater([string] $Path, [switch] $AllowMissing) {
    $args = @{
        Subitem = 'M33-BASELINE-SETUP'
        Status = 'IN PROGRESS'
        Evidence = 'fixture evidence'
        Hashes = 'fixture sha256'
        Coverage = 'NOT RUN'
        Next = 'M33-DISPLAY-GOP'
        CheckpointPath = $Path
    }
    if ($AllowMissing) { $args.AllowMissing = $true }
    return & $writer @args
}

$existingText = @'
# checkpoint fixture
| Task ID | Status | Evidence |
|---|---|---|
| M3.2-OVERALL-ACCEPTANCE | PASS | retain this row |
| M3.3-NATIVE-WORKBENCH | PENDING | old value |
| M4.x | PENDING | retain this row |
'@
$existing = New-Fixture 'replace' $existingText
$beforeHash = (Get-FileHash -LiteralPath $existing -Algorithm SHA256).Hash
$result = Invoke-Updater $existing
$afterText = [IO.File]::ReadAllText($existing)
Assert ($afterText.Contains('| M3.2-OVERALL-ACCEPTANCE | PASS | retain this row |')) 'Updater modified the preceding M3.2 row.'
Assert ($afterText.Contains('| M3.3-NATIVE-WORKBENCH | IN PROGRESS |')) 'Updater did not replace the M3.3 row.'
Assert ($afterText.Contains('fixture evidence')) 'Updater omitted new evidence.'
Assert ($afterText.Contains('| M4.x | PENDING | retain this row |')) 'Updater modified an unrelated M4.x row.'
$backups = @(Get-ChildItem -LiteralPath (Split-Path -Parent $existing) -Filter 'checkpoint-fixture.md.bak.m33.*' -File)
Assert ($backups.Count -eq 1) 'Updater did not preserve exactly one unique backup.'
Assert ((Get-FileHash -LiteralPath $backups[0].FullName -Algorithm SHA256).Hash -eq $beforeHash) 'Backup does not match the pre-update fixture.'
Assert ($result.Checkpoint -eq $existing) 'Updater returned the wrong checkpoint path.'
Assert (-not (Get-ChildItem -LiteralPath (Split-Path -Parent $existing) -Filter '.checkpoint-fixture.*.tmp' -File)) 'Updater left a temporary file behind.'

$duplicate = New-Fixture 'duplicate' ($existingText + "`n| M3.3-NATIVE-WORKBENCH | PENDING | duplicate |`n")
$duplicateRejected = $false
try { Invoke-Updater $duplicate | Out-Null } catch { $duplicateRejected = $_.Exception.Message.Contains('exactly one M3.3') }
Assert $duplicateRejected 'Updater did not reject duplicate M3.3 IDs.'

$missing = New-Fixture 'missing' "# checkpoint fixture`n| M3.2-OVERALL-ACCEPTANCE | PASS | retain this row |`n"
$missingRejected = $false
try { Invoke-Updater $missing | Out-Null } catch { $missingRejected = $_.Exception.Message.Contains('exactly one M3.3') }
Assert $missingRejected 'Updater did not reject a missing M3.3 ID by default.'

$initial = New-Fixture 'initial' "# checkpoint fixture`n| M3.2-OVERALL-ACCEPTANCE | PASS | retain this row |`n"
Invoke-Updater $initial -AllowMissing | Out-Null
$initialText = [IO.File]::ReadAllText($initial)
Assert ($initialText.Contains('| M3.3-NATIVE-WORKBENCH | IN PROGRESS |')) 'Initial insertion did not add the M3.3 row.'
Assert ($initialText.IndexOf('| M3.3-NATIVE-WORKBENCH |') -gt $initialText.IndexOf('| M3.2-OVERALL-ACCEPTANCE |')) 'Initial M3.3 row was not inserted after M3.2.'

$outside = Join-Path $env:TEMP ('aios-checkpoint-outside-' + [Guid]::NewGuid().ToString('N') + '.md')
[IO.File]::WriteAllText($outside,$existingText,[Text.UTF8Encoding]::new($false))
$outsideRejected = $false
try { Invoke-Updater $outside | Out-Null } catch { $outsideRejected = $_.Exception.Message.Contains('inside the AIOS workspace') }
Remove-Item -LiteralPath $outside -Force
Assert $outsideRejected 'Updater did not reject a checkpoint path outside D:\ai\aios.'

'PASS: replace exactly one row; reject duplicate/missing/outside paths; allow explicit initial insertion; same-directory temporary and unique verified backup.'
