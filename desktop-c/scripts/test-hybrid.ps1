# Offline Windows check. No model registration, downloads or guest disk writes.
[CmdletBinding()]
param([switch]$Benchmark)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$b = Join-Path $root 'logs/q4-comparison'
$model = Join-Path $root 'models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf'
if ((Get-FileHash -LiteralPath $model).Hash -ne '3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597') {
    throw 'Unexpected Qwen GGUF'
}
$env:CARGO_HOME = Join-Path $root '.toolchain/cargo'
$env:RUSTUP_HOME = Join-Path $root '.toolchain/rustup'
$env:RUSTUP_TOOLCHAIN = 'stable-x86_64-pc-windows-gnu'
$env:PATH = "$root/.toolchain/cargo/bin;$root/.toolchain/msys64/ucrt64/bin;$env:PATH"
$env:PYTHONUTF8 = '1'
$isa = rustc --print cfg -C target-cpu=native
if ($isa -notcontains 'target_feature="avx2"') {throw 'The benchmark requires AVX2'}
New-Item -ItemType Directory -Force -Path $b | Out-Null
$exe = Join-Path $b 'hybrid.exe'
rustc --edition 2024 -C opt-level=3 -C panic=abort -C target-cpu=x86-64 -C target-feature=+avx2 "$PSScriptRoot/hybrid-qwen.rs" -o $exe
if ($LASTEXITCODE) { throw 'Failed to build the host adapter' }
python "$PSScriptRoot/test-hybrid.py" $exe
if ($LASTEXITCODE) { throw 'CPU/CUDA smoke test failed' }
if ($Benchmark) {
    $tag = 'mixed-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
    python "$b/compare_hybrid.py" $tag
    if ($LASTEXITCODE) {throw 'CPU/CUDA benchmark failed'}
    python "$b/summarize_hybrid.py" $tag
    if ($LASTEXITCODE) {throw 'Check output IDs and projection counts'}
}
