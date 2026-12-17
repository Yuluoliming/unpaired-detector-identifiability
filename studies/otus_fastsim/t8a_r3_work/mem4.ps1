$rows = Get-CimInstance Win32_PerfRawData_PerfProc_Process | Where-Object { $_.Name -ne '_Total' -and $_.Name -ne 'Idle' }
$g = $rows | Group-Object Name | ForEach-Object { [pscustomobject]@{ n=$_.Name; cnt=$_.Count; commit_gb=[math]::Round((($_.Group | Measure-Object PageFileBytes -Sum).Sum)/1GB,2) } } | Sort-Object commit_gb -Descending | Select-Object -First 10
foreach ($r in $g) { '{0,-30} n={1,-4} commit_GB={2}' -f $r.n, $r.cnt, $r.commit_gb }
'TOTAL_GB ' + [math]::Round((($rows | Measure-Object PageFileBytes -Sum).Sum)/1GB,2)