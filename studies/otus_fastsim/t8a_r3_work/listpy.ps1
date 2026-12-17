$procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'"
foreach ($p in $procs) {
  $cl = $p.CommandLine
  if ($cl -and ($cl -match 'ladder|boot-from')) { Write-Output ("{0} | {1}" -f $p.ProcessId, $cl.Substring(0,[Math]::Min(110,$cl.Length))) }
}
Write-Output ("n_python={0}" -f $procs.Count)
