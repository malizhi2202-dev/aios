#requires -Version 7
param(
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][string]$OutDir,
    [switch]$Cuda,
    [string]$Server = (Join-Path (Split-Path (Get-Command ollama).Source) 'lib/ollama/llama-server.exe')
)
$ErrorActionPreference = 'Stop'
if (Get-Process -Name 'vmware-vmx','ollama*','llama*','report','ask','scale' -ErrorAction SilentlyContinue) { throw 'Run each benchmark separately.' }
$out = (New-Item -ItemType Directory -Path $OutDir).FullName
$questions = Get-Content "$PSScriptRoot/records/windows-questions.txt" -Encoding utf8
$modelPath = (Resolve-Path $Model).Path
$addr = [Net.IPAddress]::Loopback
$socket = [Net.Sockets.TcpListener]::new($addr,0)
$socket.Start()
$port = $socket.LocalEndpoint.Port
$socket.Stop()
$url = "http://127.0.0.1:$port"
$options = @('-m', $modelPath, '--host','127.0.0.1','--port',"$port",'-t','12','-tb','12','-np','1','--device','none','-ngl','0','-nkvo','--no-op-offload','-ctk','f16','-ctv','f16','-c','128','-b','128','-ub','128','-cram','0','--no-cache-prompt','--no-webui','--fit','off','--threads-http','1')
$backend='cpu'
if ($Cuda) {
    $backend='cuda'
    $options=@('-m',$modelPath,'--host','127.0.0.1','--port',"$port",'-t','12','-tb','12','-np','1','--device','CUDA0','-ngl','99','-ctk','f32','-ctv','f32','-c','128','-b','128','-ub','128','-cram','0','--no-cache-prompt','--no-webui','--fit','off','--threads-http','1','-lv','4')
}
$info = [ordered]@{
    modelSha256=(Get-FileHash $modelPath).Hash
    serverSha256=(Get-FileHash $Server).Hash
    flags=$options[6..($options.Length-1)]
    start=(Get-Date -Format o)
    trials=@()
}
$psi = [Diagnostics.ProcessStartInfo]::new($Server)
if ($Cuda) {
    $lib = Join-Path (Split-Path $Server) 'cuda_v13'
    $psi.Environment['GGML_BACKEND_PATH'] = Join-Path $lib 'ggml-cuda.dll'
    $psi.Environment['PATH'] = "$lib;$env:PATH"
}
$psi.UseShellExecute = $false
$psi.CreateNoWindow = $true
$psi.RedirectStandardError = $true
$psi.RedirectStandardOutput = $true
foreach ($opt in $options){$psi.ArgumentList.Add($opt)}
$p = [Diagnostics.Process]::Start($psi)
$err = $p.StandardError.ReadToEndAsync()
$stdout = $p.StandardOutput.ReadToEndAsync()
try {
    $ready=$false
    for ($i=0;$i -lt 300;$i++){
        if ($p.HasExited){throw 'llama-server exited. Check server.log.'}
        try {
            $ready=(Invoke-RestMethod "$url/health" -NoProxy -TimeoutSec 2).status -eq 'ok'
            if ($ready){break}
        } catch {}
        Start-Sleep -Milliseconds 200
    }
    if (!$ready){throw 'llama-server was not ready'}
    foreach ($r in 0..3){
        foreach ($idx in 0..1){
            $limit=if ($r){64}else{8}
            $body=@{
                prompt="<|im_start|>user`n$($questions[$idx])<|im_end|>`n<|im_start|>assistant`n"
                n_predict=$limit; temperature=0; top_k=1; repeat_penalty=1.0; seed=123
                cache_prompt=$false; return_tokens=$true; stream=$false
            } | ConvertTo-Json -Compress
            $reply=Invoke-RestMethod "$url/completion" -NoProxy -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 90
            $t=$reply.timings
            if ($t.prompt_n -ne @(16,27)[$idx] -or !$reply.tokens -or $t.cache_n -gt 0){throw "Unexpected prompt/cache or missing tokens. $($t | ConvertTo-Json -Compress)"}
            $info.trials+= [ordered]@{r=$r;idx=$idx;q=$questions[$idx];ids=$reply.tokens;answer=$reply.content;timings=$t;stop=$reply.stop_type}
            Write-Output "$r $idx $($t | ConvertTo-Json -Compress)"
        }
    }
    $info.end=Get-Date -Format o
    $info | ConvertTo-Json -Depth 8 | Set-Content "$out/llama-$backend.json" -Encoding utf8NoBOM
} finally {
    if (!$p.HasExited){$p.Kill()}
    $p.WaitForExit()
    $err.Result | Set-Content "$out/server.log"
    $stdout.Result | Set-Content "$out/server-stdout.log"
    $p.Dispose()
}
