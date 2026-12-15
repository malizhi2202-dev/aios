[CmdletBinding()]
param(
    [string]$Vmrun = 'D:\soft\vm\vmrun.exe',
    [int]$TimeoutSeconds = 90,
    [string]$ReceiptEfi = 'dist\ar5-vmware\aios-boot-receipt.efi',
    [string]$UnknownEfi = 'dist\ar5-vmware\aios-boot-unknown.efi',
    [string]$RootBundle = 'dist\ar5-vmware\AIOSROOT.BIN'
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
function Resolve-Input([string]$p) { if ([IO.Path]::IsPathRooted($p)) { [IO.Path]::GetFullPath($p) } else { [IO.Path]::GetFullPath((Join-Path $root $p)) } }
$vmrunPath=Resolve-Input $Vmrun; $receiptEfiPath=Resolve-Input $ReceiptEfi; $unknownEfiPath=Resolve-Input $UnknownEfi; $rootBundlePath=Resolve-Input $RootBundle
$bootBuilder=Join-Path $PSScriptRoot 'build-task-vmware-bootdisk.ps1'
foreach($p in @($vmrunPath,$receiptEfiPath,$unknownEfiPath,$rootBundlePath,$bootBuilder)){if(!(Test-Path -LiteralPath $p -PathType Leaf)){throw "Required input missing: $p"}}
function Get-FileSha([string]$p){(Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToUpperInvariant()}
function Get-RunningVmList{$r=& $vmrunPath -T ws list;if($LASTEXITCODE -ne 0){throw 'vmrun list failed'};@($r|%{$_.Trim()}|?{$_ -match '(?i)\.vmx$'}|Sort-Object -Unique)}
function Assert-Baseline([string[]]$b,[string]$phase){$n=@(Get-RunningVmList);if((@($b)-join "`n") -cne (@($n)-join "`n")){throw "VM inventory changed at $phase. Evidence: $runRoot"}}
function New-ServiceDisk([string]$path){
    if(Test-Path -LiteralPath $path){throw "Refusing overwrite: $path"}
    $d=[byte[]]::new(4MB)
    for($l=0;$l -lt 8192;$l++){$v=[BitConverter]::GetBytes([uint32]$l);for($w=0;$w -lt 128;$w++){[Array]::Copy($v,0,$d,$l*512+$w*4,4)}}
    $tag=[Text.Encoding]::ASCII.GetBytes('AIOS-M32-AR5-DISPOSABLE-20261130');[Array]::Clear($d,63*512,512);[Array]::Copy($tag,0,$d,63*512,$tag.Length)
    foreach($r in @(@(64,132),@(132,136),@(256,2304))){for($l=$r[0];$l -lt $r[1];$l++){[Array]::Clear($d,$l*512,512)}}
    $markerOffset=63*512
    for($i=0;$i -lt 512;$i++){$expected=if($i -lt $tag.Length){$tag[$i]}else{0};if($d[$markerOffset+$i] -ne $expected){throw "Service marker sector mismatch at byte $i"}}
    [IO.File]::WriteAllBytes($path,$d);return ,$d
}
function Get-ChangedLbas([byte[]]$a,[byte[]]$b){
    if($a.Length -ne 4MB -or $b.Length -ne 4MB){throw 'Service VMDK extent is not 4 MiB'}
    $c=[Collections.Generic.List[int]]::new()
    for($l=0;$l -lt 8192;$l++){$off=$l*512;$diff=$false;for($i=0;$i -lt 512;$i++){if($a[$off+$i] -ne $b[$off+$i]){$diff=$true;break}};if($diff){$c.Add($l)}}
    return ,$c.ToArray()
}
function Assert-Allowed([int[]]$c,[string]$phase){$bad=@($c|?{-not (($_ -ge 64 -and $_ -lt 136)-or($_ -ge 256 -and $_ -lt 2304))});if($bad.Count){throw "$phase escaped disk window: $($bad -join ',')"}}
function New-TestVm([string]$name,[string]$efiSource,[string]$dir,[string[]]$baseline){
    New-Item -ItemType Directory -Path $dir|Out-Null
    $efi=Join-Path $dir 'aios-boot.efi';$bundle=Join-Path $dir 'AIOSROOT.BIN';Copy-Item -LiteralPath $efiSource -Destination $efi;Copy-Item -LiteralPath $rootBundlePath -Destination $bundle
    $boot=Join-Path $dir 'boot.vmdk';& $bootBuilder -BootVmdk $boot -EfiFile $efi -RootFile $bundle|Set-Content -LiteralPath (Join-Path $dir 'bootdisk-build.log')
    if($LASTEXITCODE -ne 0){throw "Boot disk build failed: $name"}
    $flat=Join-Path $dir 'service-flat.vmdk';$initial=New-ServiceDisk $flat;$service=Join-Path $dir 'service.vmdk'
    $desc=@('# Disk DescriptorFile','version=1','CID=48def111','parentCID=ffffffff','createType="monolithicFlat"','RW 8192 FLAT "service-flat.vmdk" 0','ddb.adapterType = "ide"','ddb.geometry.cylinders = "8"','ddb.geometry.heads = "16"','ddb.geometry.sectors = "63"') -join [Environment]::NewLine
    [IO.File]::WriteAllText($service,$desc+[Environment]::NewLine,[Text.Encoding]::ASCII)
    $vmx=Join-Path $dir 'AIOS-M32-AR5.vmx'
    $cfg=@('.encoding = "UTF-8"','config.version = "8"','virtualHW.version = "16"','displayName = "AIOS M3.2 AR-5 VMware Guest"','guestOS = "other-64"','firmware = "efi"','uefi.secureBoot.enabled = "FALSE"','memsize = "256"','numvcpus = "1"','mks.enable3d = "FALSE"','scsi0.present = "TRUE"','scsi0.virtualDev = "lsilogic"','scsi0:0.present = "TRUE"','scsi0:0.fileName = "boot.vmdk"','scsi0:0.startConnected = "TRUE"','scsi0:0.redo = ""','ide0:0.present = "TRUE"','ide0:0.fileName = "service.vmdk"','ide0:0.deviceType = "disk"','ide0:0.startConnected = "TRUE"','ide0:0.redo = ""','serial0.present = "TRUE"','serial0.fileType = "file"','serial0.fileName = "pending-serial.log"','serial0.startConnected = "TRUE"','ethernet0.present = "FALSE"','sound.present = "FALSE"','usb.present = "FALSE"','floppy0.present = "FALSE"') -join [Environment]::NewLine
    if($cfg -match '(?i)physicaldrive'){throw 'Physical disk reference rejected'}
    $refs=[regex]::Matches($cfg,'(?im)^(?:ide\d+:\d+|scsi\d+:\d+)\.fileName = "([^"]+)"');if($refs.Count -ne 2){throw 'VMX must reference exactly two file-backed disks'}
    [IO.File]::WriteAllText($vmx,$cfg+[Environment]::NewLine,[Text.Encoding]::ASCII)
    return @{Name=$name;Dir=$dir;Vmx=$vmx;Flat=$flat;Initial=$initial;InitialHash=(Get-FileSha $flat);BootFlat=(Join-Path $dir 'boot-flat.vmdk');Baseline=$baseline}
}
function Run-Phase([hashtable]$vm,[string]$phase,[string]$marker,[string[]]$required){
    $sn="vmware-ar5-$($vm.Name)-$phase-serial.log";$serial=Join-Path $vm.Dir $sn;$out=Join-Path $vm.Dir "vmrun-$phase-out.log";$err=Join-Path $vm.Dir "vmrun-$phase-err.log"
    foreach($p in @($serial,$out,$err)){if(Test-Path -LiteralPath $p){throw "Refusing overwrite: $p"}}
    $cfg=[regex]::Replace([IO.File]::ReadAllText($vm.Vmx),'(?m)^serial0\.fileName = "[^"]*"',"serial0.fileName = `"$sn`"");[IO.File]::WriteAllText($vm.Vmx,$cfg,[Text.Encoding]::ASCII)
    Assert-Baseline $vm.Baseline "$($vm.Name)/$phase before"
    $proc=Start-Process -FilePath $vmrunPath -ArgumentList @('-T','ws','start',('"'+$vm.Vmx+'"'),'nogui') -WorkingDirectory $vm.Dir -WindowStyle Hidden -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
    $t=[Diagnostics.Stopwatch]::StartNew();while(-not $proc.HasExited -and $t.Elapsed.TotalSeconds -lt 45){Start-Sleep -Milliseconds 100}
    if(-not $proc.HasExited){throw "vmrun start timeout: $($vm.Name)/$phase"};if($proc.ExitCode -ne 0){throw "vmrun start failed $($proc.ExitCode): $($vm.Name)/$phase"}
    $guest='';$seen=$false;$t.Restart()
    while($t.Elapsed.TotalSeconds -lt $TimeoutSeconds){$running=@(Get-RunningVmList);if(Test-Path -LiteralPath $serial){try{$guest=[IO.File]::ReadAllText($serial)}catch{$guest=''}};if($guest -match 'AIOS SELFTEST FAIL|AIOS AR5 FAIL'){break};if($guest.Contains($marker)){$seen=$true;break};if(-not($running|?{$_ -ieq $vm.Vmx})){break};Start-Sleep -Milliseconds 200}
    $running=@(Get-RunningVmList);if($running|?{$_ -ieq $vm.Vmx}){& $vmrunPath -T ws stop $vm.Vmx hard|Out-Null;if($LASTEXITCODE -ne 0){throw "Could not stop own test guest $($vm.Vmx)"}}
    Assert-Baseline $vm.Baseline "$($vm.Name)/$phase after stop"
    if(Test-Path -LiteralPath $serial){$guest=[IO.File]::ReadAllText($serial);if($guest.Contains($marker)){$seen=$true}};if(-not $seen -or -not $guest.Contains($marker)){throw "Missing $marker at $($vm.Name)/$phase. Evidence: $($vm.Dir)"};if($guest -match 'AIOS SELFTEST FAIL|AIOS AR5 FAIL'){throw "Guest selftest failed: $serial"}
    foreach($m in $required){if(-not $guest.Contains($m)){throw "Missing guest marker ${m}: $serial"}}
    return [pscustomobject]@{Serial=$serial;Text=$guest;Out=$out;Err=$err}
}

$baseline=@(Get-RunningVmList);$runId=[Guid]::NewGuid().ToString('N').Substring(0,12);$runRoot=Join-Path (Join-Path $root 'dist\ar5-vmware') "ar5-vmware-$runId"
if(Test-Path -LiteralPath $runRoot){throw "Refusing to reuse $runRoot"};New-Item -ItemType Directory -Path $runRoot|Out-Null
$vms=@();$runs=@{};$lines=[Collections.Generic.List[string]]::new()
try{
    $receipt=New-TestVm 'receipt' $receiptEfiPath (Join-Path $runRoot 'receipt') $baseline;$unknown=New-TestVm 'unknown' $unknownEfiPath (Join-Path $runRoot 'unknown') $baseline;$vms=@($receipt,$unknown)
    foreach($vm in $vms){$lines.Add("VM=$($vm.Name) VMX_SHA256=$(Get-FileSha $vm.Vmx) BOOT_SHA256=$(Get-FileSha $vm.BootFlat) SERVICE_INITIAL_SHA256=$($vm.InitialHash)")}
    $common=@('AIOS EFI ENTRY','AIOS AR5 DEVICE READY','AIOS M0 MEMORY PASS','AIOS M1 PASS','AIOS M2.1 PASS')
    $steps=@(
        @{Vm=$receipt;Phase='boot1';Marker='AIOS AR5 AWAITING B COMPLETED';Extra=@('AIOS AR5 SYSCALL op=6 workspace=11 requested=22 result=-1','AIOS AR5 APPROVAL PAUSED')},
        @{Vm=$receipt;Phase='boot2';Marker='AIOS AR5 QEMU PASS';Extra=@('AIOS AR5 APPROVAL RESTORED','AIOS AR5 SYSCALL op=3 workspace=11 requested=11 result=0','AIOS AR5 SYSCALL op=7 workspace=11 requested=11 result=-22','AIOS AR5 TEST ADAPTER INVOKE workspace=11 workflow=1095906561 count=1 result=73','AIOS AR5 RECEIPT REPLAY workspace=11 result=73')},
        @{Vm=$receipt;Phase='boot3';Marker='AIOS AR5 RECEIPT REPLAY PASS';Extra=@('AIOS AR5 RECEIPT RESTORED','AIOS AR5 RECEIPT REPLAY workspace=11 result=73','AIOS AR5 RECEIPT REPLAY PASS adapter_invocations=0')},
        @{Vm=$unknown;Phase='boot1';Marker='AIOS AR5 AWAITING B COMPLETED';Extra=@('AIOS AR5 SYSCALL op=6 workspace=11 requested=22 result=-1','AIOS AR5 APPROVAL PAUSED')},
        @{Vm=$unknown;Phase='boot2';Marker='AIOS AR5 DISPATCHING RESET';Extra=@('AIOS AR5 APPROVAL RESTORED','AIOS AR5 SYSCALL op=3 workspace=11 requested=11 result=0','AIOS AR5 SYSCALL op=7 workspace=11 requested=11 result=-22')},
        @{Vm=$unknown;Phase='boot3';Marker='AIOS AR5 UNKNOWN NO RETRY';Extra=@('AIOS AR5 UNKNOWN NO RETRY adapter_invocations=0 workspace=11')}
    )
    foreach($s in $steps){$vm=$s.Vm;$before=[IO.File]::ReadAllBytes($vm.Flat);$bootBefore=Get-FileSha $vm.BootFlat;$r=Run-Phase $vm $s.Phase $s.Marker ($common+$s.Extra);$runs["$($vm.Name)-$($s.Phase)"]=$r;$after=[IO.File]::ReadAllBytes($vm.Flat);$changed=Get-ChangedLbas $before $after;Assert-Allowed $changed "$($vm.Name)/$($s.Phase)";if((Get-FileSha $vm.BootFlat)-ne $bootBefore){throw 'Boot disk changed'};$lines.Add("RUN $($vm.Name)/$($s.Phase) marker=$($s.Marker) serial=$(Get-FileSha $r.Serial) vmrun_out=$(Get-FileSha $r.Out) vmrun_err=$(Get-FileSha $r.Err)");$lines.Add("DISK $($vm.Name)/$($s.Phase) changed_lbas=$($changed -join ',') unauthorized=0 service=$(Get-FileSha $vm.Flat) boot=$bootBefore")}
    $receiptCalls=0;$unknownCalls=0;foreach($phase in @('boot1','boot2','boot3')){$receiptCalls+=[regex]::Matches($runs["receipt-$phase"].Text,'AIOS AR5 TEST ADAPTER INVOKE').Count;$unknownCalls+=[regex]::Matches($runs["unknown-$phase"].Text,'AIOS AR5 TEST ADAPTER INVOKE').Count};if($receiptCalls -ne 1 -or $unknownCalls -ne 0){throw "Adapter totals receipt=$receiptCalls unknown=$unknownCalls"}
    foreach($vm in $vms){$count=if($vm.Name -eq 'receipt'){$receiptCalls}else{$unknownCalls};$lines.Add("FINAL $($vm.Name) service=$(Get-FileSha $vm.Flat) boot=$(Get-FileSha $vm.BootFlat) adapter_calls=$count")}
    Assert-Baseline $baseline 'AR-5 VMware final';$lines.Add('PASS VMware receipt replay and Unknown no-retry; baseline VM inventory restored; file-backed test disks only.')
    $result=Join-Path $runRoot 'AR-5-VMWARE-RESULT.txt';[IO.File]::WriteAllLines($result,$lines,[Text.UTF8Encoding]::new($false));Get-Content -LiteralPath $result
}finally{
    foreach($vm in $vms){if($vm -and (Test-Path -LiteralPath $vm.Vmx)){$active=@(Get-RunningVmList);if($active|?{$_ -ieq $vm.Vmx}){& $vmrunPath -T ws stop $vm.Vmx hard|Out-Null;if($LASTEXITCODE -ne 0){throw "Could not stop own test VM: $($vm.Vmx)"}}}}
    Assert-Baseline $baseline 'AR-5 VMware cleanup'
}
