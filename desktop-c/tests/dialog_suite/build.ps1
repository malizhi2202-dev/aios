param([Parameter(Mandatory)][ValidatePattern('^[a-z0-9-]+$')][string]$Batch)
$ErrorActionPreference='Stop'
$labName=if($env:AIOS_QA_LAB){$env:AIOS_QA_LAB}else{'qa1500'}
if($labName -notmatch '^qa[a-z0-9-]+$'){ throw 'Invalid QA lab name' }
$lab=(Resolve-Path "$PSScriptRoot\..\..\dist\$labName").Path
$stage="$lab\desktop-c"
$dest="$lab\$Batch"
$root=(Resolve-Path "$PSScriptRoot\..\..\..").Path
$env:CARGO_HOME="$root\.toolchain\cargo"
$env:RUSTUP_HOME="$root\.toolchain\rustup"
$env:RUSTUP_TOOLCHAIN='stable-x86_64-pc-windows-gnu'
$env:PATH="$env:CARGO_HOME\bin;$root\.toolchain\msys64\mingw64\bin;$env:PATH"
$rows=Get-Content -LiteralPath "$lab\$Batch.json" -Raw -Encoding utf8 | ConvertFrom-Json
if(!$rows.Count){throw 'No cases'}
$questions=foreach($r in $rows){
    if($r.q -match '[\r\n]' -or [Text.Encoding]::UTF8.GetByteCount($r.q) -gt 256){throw $r.q}
    if ($r.setup) {
        if($r.cont -or $r.setup -notmatch '^(terminal|desktop|panel[1-7]|chat)$'){throw 'Bad precondition'}
        "$($r.setup)|$($r.q)"
    } elseif($r.cont){"next|$($r.q)"}else{"new|$($r.q)"}
}
[IO.File]::WriteAllLines("$stage\user\questions.txt",[string[]]$questions,[Text.UTF8Encoding]::new($false))
Copy-Item "$PSScriptRoot\batch.rs" "$stage\user\batch.rs"
$wb=[IO.File]::ReadAllText("$lab\..\..\user\workbench.rs")
if($Batch -like 'flow*') {
    $wb=$wb.Replace('fn open_panel(&mut self, panel: Panel) {','fn open_panel(&mut self, panel: Panel) { syscall(72,86,panel as u64,0,0,0);')
}
if(!$wb.Contains('model_ui::smoke();')){throw 'Guest start hook changed'}
[IO.File]::WriteAllText("$stage\user\workbench.rs", $wb.Replace('model_ui::smoke();',"model_ui::smoke();"+[Environment]::NewLine+'        qa_run();')+[Environment]::NewLine+'include!("batch.rs");')
$env:AIOS_GUEST_QWEN='1'
$env:AIOS_QWEN_SMOKE='0'
& "$stage\scripts\build-task-bundle.ps1" -M33Workbench -M33Interactive *> "$lab\$Batch-build.log"
New-Item -ItemType Directory -Path $dest | Out-Null
Copy-Item "$lab\service*.vmdk" $dest
$vmx=Get-Content "$lab\template.vmx" | Where-Object {$_ -notmatch 'uuid|redo|vmxf|scoreboard|Shutdown|RemoteDisplay'}
$vmx=$vmx.Replace('AIOS Interrupt Test',"AIOS QA $Batch").Replace('aios-latest-serial.log','guest.log')
$vmx=$vmx -replace '^scsi0:1\.fileName = .*$',('scsi0:1.fileName = "'+$lab+'\disk\model.vmdk"')
if($vmx -notcontains 'ethernet0.present = "FALSE"' -or $vmx -notcontains ('scsi0:1.fileName = "'+$lab+'\disk\model.vmdk"')){throw 'VM isolation check failed'}
Set-Content -LiteralPath "$dest\qa.vmx" -Value $vmx -Encoding ascii
& "$stage\scripts\build-task-vmware-bootdisk.ps1" -BootVmdk "$dest\boot.vmdk" -EfiFile "$lab\aios-boot.efi" -RootFile "$stage\dist\AIOSROOT.BIN"
