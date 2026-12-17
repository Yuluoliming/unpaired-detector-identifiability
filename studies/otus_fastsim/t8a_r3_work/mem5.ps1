$rows = Get-CimInstance Win32_PerfRawData_PerfProc_Process | Where-Object { $_.Name -ne '_Total' -and $_.Name -ne 'Idle' }
$py = $rows | Where-Object { $_.Name -like 'python*' }
'python_n ' + $py.Count
'python_commit_GB ' + [math]::Round((($py | Measure-Object PageFileBytes -Sum).Sum)/1GB,2)
$dsh = $rows | Where-Object { $_.Name -like 'DeepSeek*' }
'dsh_commit_GB ' + [math]::Round((($dsh | Measure-Object PageFileBytes -Sum).Sum)/1GB,2)
$no = $rows | Where-Object { $_.Name -like 'node*' }
'node_commit_GB ' + [math]::Round((($no | Measure-Object PageFileBytes -Sum).Sum)/1GB,2)
$cl = $rows | Where-Object { $_.Name -like 'claude*' }
'claude_commit_GB ' + [math]::Round((($cl | Measure-Object PageFileBytes -Sum).Sum)/1GB,2)