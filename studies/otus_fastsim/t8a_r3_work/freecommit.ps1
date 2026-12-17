$os = Get-CimInstance Win32_OperatingSystem
$free = [math]::Round($os.FreeVirtualMemory/1MB, 2)
$lim = [math]::Round($os.TotalVirtualMemorySize/1MB, 2)
$pf = [math]::Round($os.FreePhysicalMemory/1MB, 2)
Write-Output ("{0}" -f $free)
