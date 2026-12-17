$os = Get-CimInstance Win32_OperatingSystem
'commitLimit_GB ' + [math]::Round($os.TotalVirtualMemorySize/1MB,2)
'commitFree_GB ' + [math]::Round($os.FreeVirtualMemory/1MB,2)
'physTotal_GB ' + [math]::Round($os.TotalVisibleMemorySize/1MB,2)
'physFree_GB ' + [math]::Round($os.FreePhysicalMemory/1MB,2)
(Get-Process python -ErrorAction SilentlyContinue | Measure-Object).Count