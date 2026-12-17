$ErrorActionPreference = 'Stop'
$env:PYTHONPATH = 'repo\src;code'
$py = (Resolve-Path 'C:\Users\AhrixMarin\Desktop\otus_program\.venv\Scripts\python.exe').Path
$root = (Get-Location).Path
$log = 'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_work\watch_boot2.log'
function Log($m) { "$m $(Get-Date -Format o)" | Out-File -Append -Encoding utf8 $log }
function Boot($r) {
  $d = "C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_work\diag_${r}_nominal.npz"
  $j = "C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r3\Y4_ladder_${r}_nominal.json"
  if (-not ((Test-Path $d) -and (Test-Path $j))) { Log "NOTREADY $r"; return $null }
  $o = "C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_work\boot_${r}.log"
  $a = @('C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code\t8a_r3_ladder_onia.py','--region',$r,'--boot-from',$d,'--bootstrap-of',$j,'--merge-into',$j,'--n-boot','100','--tag','nominal')
  $p = Start-Process -FilePath $py -ArgumentList $a -WorkingDirectory $root -NoNewWindow -PassThru -RedirectStandardOutput $o -RedirectStandardError "C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_work\boot_${r}.err"
  Log "START $r pid=$($p.Id)"
  return $p
}
$procs = @()
$p1 = Boot 'psi2s'; if ($p1) { $procs += $p1 }
$p2 = Boot 'ups';   if ($p2) { $procs += $p2 }
$deadline = (Get-Date).AddHours(4)
while (-not ((Test-Path 'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_work\diag_jpsi_nominal.npz') -and (Test-Path 'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r3\Y4_ladder_jpsi_nominal.json'))) {
  if ((Get-Date) -gt $deadline) { Log 'TIMEOUT waiting for jpsi'; break }
  Start-Sleep -Seconds 30
}
$p3 = Boot 'jpsi'; if ($p3) { $procs += $p3 }
foreach ($p in $procs) { $p.WaitForExit(); Log "EXIT pid=$($p.Id) code=$($p.ExitCode)" }
Log 'DONE all'