param([string]$Run='hidden-heads')
$ErrorActionPreference='Stop'
$root=(Resolve-Path "output/$Run").Path
$env:CARGO_TARGET_DIR="$root/test-target"
$env:RUSTFLAGS='-C target-cpu=native'
Push-Location "$root/bench-src"
try {
 if((Test-Path ../host-test.log) -or (Test-Path ../no-default-test.log)){throw 'existing logs'}
 cargo test --locked --offline --lib --features host *> ../host-test.log
 if($LASTEXITCODE){Get-Content ../host-test.log -Tail 25; throw 'host tests'}
 cargo test --locked --offline --lib --no-default-features *> ../no-default-test.log
 if($LASTEXITCODE){Get-Content ../no-default-test.log -Tail 25; throw 'library tests'}
 Get-Content ../host-test.log,../no-default-test.log | Select-String 'test result'
} finally { Pop-Location }
