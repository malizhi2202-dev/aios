$ErrorActionPreference='Stop'
$dir='docs/benchmark/records/lab-q8-restore-0097-0098/cold'
$file=Join-Path $dir 'host.csv'
$stream=[System.IO.File]::Open([IO.Path]::GetFullPath($file),[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::Read)
$writer=[IO.StreamWriter]::new($stream)
$writer.AutoFlush=$true
try {
    $writer.WriteLine('time_ms,read_Bps,write_Bps,read_ops,queue_now,avg_read_queue,read_pct,cpu_perf_pct,cpu_MHz,cpu_load_pct,available_MiB')
    $limit=[datetime]::UtcNow.AddMinutes(13)
    while([datetime]::UtcNow -lt $limit){
        $drive=Get-CimInstance -ClassName Win32_PerfFormattedData_PerfDisk_PhysicalDisk -Filter "Name='0 C: D:'"
        $cpu=Get-CimInstance -ClassName Win32_PerfFormattedData_Counters_ProcessorInformation -Filter "Name='_Total'"
        $memory=Get-CimInstance -ClassName Win32_PerfFormattedData_PerfOS_Memory
        if(!$drive -or !$cpu -or !$memory){throw 'Missing counters'}
        $writer.WriteLine((@([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds(),$drive.DiskReadBytesPersec,$drive.DiskWriteBytesPersec,$drive.DiskReadsPersec,$drive.CurrentDiskQueueLength,$drive.AvgDiskReadQueueLength,$drive.PercentDiskReadTime,$cpu.PercentProcessorPerformance,$cpu.ProcessorFrequency,$cpu.PercentProcessorTime,$memory.AvailableMBytes) -join ','))
        if(Test-Path -LiteralPath "$dir/trace2_1.txt"){
            if((Get-Content -LiteralPath "$dir/trace2_1.txt" -Tail 1) -match '"status":'){break}
        }
        if(Test-Path -LiteralPath "$dir/end-sampling.txt"){break}
        Start-Sleep -Milliseconds 1100
    }
} finally { $writer.Dispose() }
