# Diagnostic only. Replays verified prompts and saved prefixes against the local reference.
param([Parameter(Mandatory)][string]$Model,[Parameter(Mandatory)][string]$Reference,[Parameter(Mandatory)][string]$OutDir,[Parameter(Mandatory)][string]$Comparison)
$ErrorActionPreference='Stop'
$lib=Join-Path (Split-Path (Get-Command ollama).Source) 'lib/ollama'
$env:GGML_BACKEND_PATH="$lib/cuda_v13/ggml-cuda.dll"
$env:PATH="$lib/cuda_v13;$env:PATH"
if ((Get-FileHash -LiteralPath $Model).Hash -ne '3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597'){throw 'wrong model'}
$questions=@(Get-Content "$PSScriptRoot/questions.inc" -Encoding utf8 | ForEach-Object {if($_ -match '^\s*(".*"),$'){$Matches[1] | ConvertFrom-Json}})
if($questions.Count -ne 8){throw 'missing fixtures'}
New-Item -ItemType Directory -Force $OutDir|Out-Null
$port=Get-Random -Minimum 51300 -Maximum 61000
$err="$OutDir/inspect-server.log"
$params=@('-m',('"{0}"' -f $Model),'--host','127.0.0.1','--port',$port,'-np','1','-ngl','99','-c','256','-t','1','-tb','1','-b','512','-ub','128','-cram','0','--no-cache-prompt','--no-webui','--offline','--no-warmup','-lv','4')
$proc=Start-Process -PassThru -WindowStyle Hidden -FilePath "$lib/llama-server.exe" -ArgumentList $params -RedirectStandardError $err -RedirectStandardOutput "$OutDir/inspect-stdout.log"
function Invoke-ReferenceRequest($Path,$Data){
    $bytes=[Text.Encoding]::UTF8.GetBytes(($Data|ConvertTo-Json -Compress -Depth 5))
    Invoke-RestMethod -Uri "http://127.0.0.1:$port/$Path" -Method Post -ContentType 'application/json; charset=utf-8' -Body $bytes -TimeoutSec 180
}
try{
    $clock=[Diagnostics.Stopwatch]::StartNew()
    while(!(Select-String -Path $err -Pattern 'listening on http' -Quiet)){
        if($proc.HasExited -or $clock.Elapsed.TotalSeconds -gt 150){Get-Content $err -Tail 4;throw 'reference not ready'}
        Start-Sleep -Milliseconds 300
    }
    for($i=0;$i -lt $questions.Count;$i++){
        $p="<|im_start|>user`n$($questions[$i])<|im_end|>`n<|im_start|>assistant`n"
        $ids=(Invoke-ReferenceRequest 'tokenize' @{content=$p;add_special=$false;parse_special=$true}).tokens
        if($ids[0] -ne 151644){throw 'unexpected chat template'}
        Set-Content -LiteralPath "$OutDir/input-$i.txt" -Value ($ids -join ',') -Encoding ascii
        "prompt=$i ids=$($ids -join ',')"
    }
    $cases=Get-Content -LiteralPath $Comparison | ForEach-Object {
       if($_ -match '^compare n=8 trial=1 i=(\d+) .*generated=(\d+)/(\d+) same_prefix=(\d+)' -and ($Matches[2] -ne $Matches[4] -or $Matches[3] -ne $Matches[4])){[pscustomobject]@{Slot=[int]$Matches[1];Prefix=[int]$Matches[4]}}
    }
    foreach($case in $cases){
        $i=$case.Slot
        $ref=Get-Content "$Reference/llama-8-1-$i.json" -Raw | ConvertFrom-Json
        [int[]]$prefix=(Get-Content "$OutDir/input-$i.txt") -split ','
        if($ref.stream_only){throw 'whole responses required'}
        if($case.Prefix -gt 0){$prefix+=@($ref.tokens|Select-Object -First $case.Prefix)}
        $response=Invoke-ReferenceRequest 'completion' @{prompt=$prefix;n_predict=1;n_probs=5;cache_prompt=$false;temperature=0;repeat_penalty=1.0;return_tokens=$true;stream=$false}
        if ($response.timings.prompt_n -ne $prefix.Length){throw 'prefix length changed'}
        $response.completion_probabilities|ConvertTo-Json -Depth 8 | Set-Content "$OutDir/scores-$i.json" -Encoding UTF8
        "slot=$i prefix=$($case.Prefix) replay=$($response.tokens) saved=$($ref.tokens[$case.Prefix])"
    }
}finally{if(!$proc.HasExited){$proc.Kill();$proc.WaitForExit()}}
