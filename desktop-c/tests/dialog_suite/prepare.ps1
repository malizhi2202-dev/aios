# Prepare an isolated QA build. Requires the local guest-qwen toolchain,
# a release EFI and the verified reference VM fixture. Never uses live disks.
param(
    [string]$Fixture='interrupt-vm-1215',
    [string]$Kernel='target\x86_64-unknown-uefi\release\aios-boot.efi'
)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot\..\..").Path
$labName=if($env:AIOS_QA_LAB){$env:AIOS_QA_LAB}else{'qa1500'}
if($labName -notmatch '^qa[a-z0-9-]+$'){ throw 'Invalid QA lab name' }
$lab=Join-Path $root "dist\$labName"
if(Test-Path -LiteralPath $lab){throw 'Preserve or relocate the existing qa1500 run before starting a new one.'}
$source=(Resolve-Path -LiteralPath "$root\dist\$Fixture").Path
if(Get-ChildItem -LiteralPath $source -Filter '*.lck'){throw 'Use a stopped, disposable QA fixture.'}
New-Item -ItemType Directory -Path "$lab\desktop-c\tests","$lab\aios-inference","$lab\disk" | Out-Null
foreach($name in 'src','user','scripts','Cargo.lock','Cargo.toml'){
    Copy-Item -LiteralPath "$root\$name" -Destination "$lab\desktop-c" -Recurse
}
Copy-Item -LiteralPath "$root\tests\fixtures" -Destination "$lab\desktop-c\tests" -Recurse
Copy-Item -LiteralPath "$root\..\aios-inference\src" -Destination "$lab\aios-inference" -Recurse
Copy-Item "$root\dist\qwen-model\model*.vmdk" "$lab\disk"
Copy-Item -LiteralPath "$root\$Kernel" -Destination "$lab\aios-boot.efi"
Copy-Item "$PSScriptRoot\*.json" "$lab"
Copy-Item -LiteralPath "$source\test.vmx" -Destination "$lab\template.vmx"
Copy-Item "$source\service*.vmdk" "$lab"
node -e "const f=require('node:fs'),p=require('node:path'); f.writeFileSync(p.join(process.argv[1],'flows.json'),JSON.stringify(require(p.join(process.argv[2],'flows.cjs'))))" $lab $PSScriptRoot
if($LASTEXITCODE){throw 'Failed to generate flow cases'}
