param([Parameter(Mandatory)][string]$Model,[Parameter(Mandatory)][string]$OutDir,[switch]$Streaming,[switch]$Questions,[switch]$WholeResponses,[ValidateSet(1,2,4,8)][int[]]$Concurrency=@(1,2,4,8))
$ErrorActionPreference="Stop"
$ol=Split-Path (Get-Command ollama).Source
$backend=Join-Path $ol 'lib/ollama/cuda_v13'
$server=Join-Path $ol 'lib/ollama/llama-server.exe'
$env:GGML_BACKEND_PATH="$backend/ggml-cuda.dll"
$env:PATH="$backend;$env:PATH"
if ((Get-FileHash -LiteralPath $Model).Hash -ne '3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597'){throw "Model mismatch"}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
rustc --edition 2024 -O "$PSScriptRoot/llama_reference.rs" -o "$OutDir/llama-ref.exe"
if($LASTEXITCODE){throw 'reference build failed'}
$extra=@()
if ($WholeResponses -and (!$Questions -or $Streaming)) {throw 'WholeResponses needs Questions without Streaming'}
if ($Questions) { $Streaming=!$WholeResponses }
if ($Streaming) { $extra=@('--stream') }
if ($Questions) { $extra+='--questions' }
Push-Location $OutDir
try {
foreach($n in $Concurrency) {
  $port=Get-Random -Minimum 51030 -Maximum 61000
  $stderr="$OutDir/llama-cuda-$n.log"
  $params=@('-m',('"{0}"' -f $Model),'--host','127.0.0.1','--port',$port,'-np',$n,'-ngl','99','-c',($n*256),'-t','1','-tb','1','-b','512','-ub','128','-cram','0','--no-cache-prompt','--no-webui','--offline','-lv','4')
  $serverProcess=Start-Process -PassThru -WindowStyle Hidden -FilePath $server -ArgumentList $params -RedirectStandardError $stderr -RedirectStandardOutput "$OutDir/llama-stdout-$n.log"
  try{
    $clock=[Diagnostics.Stopwatch]::StartNew()
    while(!(Select-String -Path $stderr -Pattern 'listening on http' -Quiet)){
        if($serverProcess.HasExited -or $clock.Elapsed.TotalSeconds -gt 180){ Get-Content $stderr -Tail 5;throw 'server start failed'}
        Start-Sleep -Milliseconds 300
    }
    if(!(Select-String -Path $stderr -Pattern 'offloaded 37/37' -Quiet)){Get-Content $stderr |Select-String 'offloaded|CUDA0' |Select-Object -Last 4; throw 'incomplete offload'}
    & "$OutDir/llama-ref.exe" $port $n @extra |Tee-Object "$OutDir/llama-trials-$n.log"
    if($LASTEXITCODE){throw 'benchmark failed'}
    if ($Streaming -and @(Select-String -Path "$OutDir/llama-trials-$n.log" -Pattern '^timing ').Count -ne (3*$n)){throw 'missing stream samples'}
  }finally{if(!$serverProcess.HasExited){$serverProcess.Kill();$serverProcess.WaitForExit()}}
}
} finally {Pop-Location}
