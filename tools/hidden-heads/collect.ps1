param([string]$Run='hidden-heads',[int]$Start=1)
$ErrorActionPreference="Stop"
$root=(Resolve-Path "output/$Run").Path
$env:AIOS_PINNED='1'
$env:AIOS_DISABLE_GRAPHS=$null
$env:AIOS_CPU_THREADS='12'
$env:AIOS_CPU_REPACK='1'
foreach($id in $Start..12){
  $tag='{0:D4}' -f $id
  $set=Get-ChildItem "docs/benchmark/inference-sets/$tag-*.tsv"
  if($set.Count -ne 1){throw 'set'}
  $env:HIDDEN_OUT="$root/$tag.bin"
  if((Test-Path $env:HIDDEN_OUT) -or (Test-Path "$root/$tag.txt")){throw 'existing record'}
  & "$root/collect.exe" models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf tensor $set.FullName 1 > "$root/$tag.txt" 2> "$root/$tag.err"
  if($LASTEXITCODE){Get-Content "$root/$tag.err" -Tail 6;throw $tag}
  Write-Output "$tag $((Get-Item $env:HIDDEN_OUT).Length / 10252)"
}
