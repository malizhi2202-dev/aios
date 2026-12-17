$ErrorActionPreference='Stop'
$root='output/cpu-ffn'
foreach($stage in 'replay','mixed'){
 $flag="--$stage"
 if(Test-Path "$root/$stage-summary.json"){
  node tools/cpu-ffn/check.cjs $root $flag
 }else{
  node tools/cpu-ffn/check.cjs $root $flag --save
 }
 if($LASTEXITCODE){throw "check $stage"}
 if(!(Test-Path "$root/$stage.html")){
  node tools/cpu-ffn/report.cjs $root $flag
  if($LASTEXITCODE){throw "report $stage"}
 }
}
./tools/cpu-ffn/queue.ps1 -Stage fresh
node tools/cpu-ffn/check.cjs $root --save
if($LASTEXITCODE){throw 'fresh check'}
node tools/cpu-ffn/report.cjs $root
if($LASTEXITCODE){throw 'report'}
./tools/cpu-ffn/validate.ps1 -Arm flow
./tools/cpu-ffn/audit.ps1
node tools/cpu-ffn/pairs.cjs
if($LASTEXITCODE){throw 'audit'}
