# Offline AIOS host inference, Qwen3 4B by default. PowerShell 7 on Windows.
[CmdletBinding()]
param(
    [Parameter(Position=0)][string[]]$Prompts,
    [ValidateRange(1,512)][int]$Tokens=64,
    [ValidateRange(1,8)][int]$Batch=1,
    [ValidateRange(0,4)][int]$Prefetch=2,
    [switch]$KvInt8,
    [switch]$NoLog
)
$ErrorActionPreference='Stop'
if (!$Prompts) { $Prompts=@(Read-Host "AIOS Qwen3 4B") }
if ($Prompts.Count -eq 0 -or $Prompts.Where({[string]::IsNullOrWhiteSpace($_)}).Count) {throw 'Please supply a question.'}
$runner=Join-Path $PSScriptRoot 'R1-CONCURRENT-INFERENCE\scripts\run-native-gemma.ps1'
& $runner -Model qwen4 -Prompts $Prompts -Tokens $Tokens -Batch $Batch -Prefetch $Prefetch -KvInt8:$KvInt8 -NoLog:$NoLog
