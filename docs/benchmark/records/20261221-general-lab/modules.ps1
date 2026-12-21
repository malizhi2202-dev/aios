# PowerShell 7, repository root. Sample only the lab processes started here.
$ErrorActionPreference = 'Stop'
foreach ($name in '4','06','35') {
    $config = Get-Content "$PSScriptRoot/final/$name.json" -Raw | ConvertFrom-Json
    $info = [Diagnostics.ProcessStartInfo]::new((Resolve-Path 'output/aios-lab/release/aios-lab.exe').Path)
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.WindowStyle = 'Hidden'
    $info.RedirectStandardInput = $info.RedirectStandardOutput = $info.RedirectStandardError = $true
    foreach ($key in @($info.Environment.Keys)) {
        if ($key.StartsWith('AIOS_')) { [void]$info.Environment.Remove($key) }
    }
    foreach ($item in $config.opts.PSObject.Properties) { $info.Environment[$item.Name] = $item.Value }
    $is35 = $name -eq '35'
    $params = if ($is35) { 'waves','models/qwen4-parts','output/qwen4-q8-v1','96','1' } else { $config.args }
    foreach ($item in $params) { $info.ArgumentList.Add($item) }
    $proc = [Diagnostics.Process]::Start($info)
    try {
        $line = if ($is35) { $proc.StandardOutput } else { $proc.StandardError }
        do {
            $pending = $line.ReadLineAsync()
            if (!$pending.Wait(60000)) { throw 'Model loading timed out' }
            $message = $pending.Result
            if ($null -eq $message) { throw 'Model did not become ready' }
            $message
        } until ($message -match '^(preload_ready|ready) ')
        $names = @($proc.Modules | ForEach-Object { $_.ModuleName } | Sort-Object -Unique)
        $names | Out-File "$PSScriptRoot/modules-$name.txt" -NoClobber
        if ($names -notcontains 'aios-lab.exe' -or ($names -contains 'aios_dx12.dll') -ne $is35) {
            throw "Unexpected backend for $name"
        }
        if ($names -match '^(nvcuda|cuda|cublas|cudnn|onnxruntime|torch|llama|nvinfer)') { throw 'Unexpected runtime' }
    } finally {
        $proc.StandardInput.Close()
        $proc.StandardError.ReadToEnd()
        $proc.StandardOutput.ReadToEnd()
        $proc.WaitForExit()
        $status = $proc.ExitCode
        $proc.Dispose()
    }
    if ($status -ne 0) { throw "Lab exited with $status" }
}
