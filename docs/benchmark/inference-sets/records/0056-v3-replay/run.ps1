$d='docs/benchmark/inference-sets/records/0056-v3-replay'
$env:AIOS_CPU_TILE_MODE='matrix'
$env:AIOS_PINNED='1'
$env:AIOS_DRAFT_MAX='3'
foreach($tag in 'original','fresh'){
 $promptFile=if($tag -eq 'original'){'docs/benchmark/records/qwen3-small-20261219/prompts-0045.tsv'}else{"$d/prompts.tsv"}
 if(Test-Path "$d/$tag.txt"){throw 'preserve evidence'}
 "$tag start $(Get-Date -Format o)" | Add-Content "$d/status.txt"
 & aios-inference/target/release/examples/guide.exe bench models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf $promptFile 64 8 models/Qwen3-0.6B-Q4_K_M.gguf 2>&1 | Out-File "$d/$tag.txt" -Width 50000
 "$tag exit=$LASTEXITCODE $(Get-Date -Format o)" | Add-Content "$d/status.txt"
 if($LASTEXITCODE){throw $tag}
}
