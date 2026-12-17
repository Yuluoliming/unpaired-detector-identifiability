$ErrorActionPreference = 'Stop'
$env:PYTHONPATH = "repo\src;code"
$regions = @('jpsi','psi2s','ups')
$deadline = (Get-Date).AddHours(5)
foreach ($r in $regions) {
  $d = "C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_work\diag_${r}_nominal.npz"
  $j = "C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r3\Y4_ladder_${r}_nominal.json"
  while (-not ((Test-Path $d) -and (Test-Path $j))) {
    if ((Get-Date) -gt $deadline) { "TIMEOUT waiting for $r" | Out-File -Append -Encoding utf8 C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_work\watch_boot.log; break }
    Start-Sleep -Seconds 60
  }
  if (-not ((Test-Path $d) -and (Test-Path $j))) { continue }
  "START bootstrap $r $(Get-Date -Format o)" | Out-File -Append -Encoding utf8 C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_work\watch_boot.log
  & C:\Users\AhrixMarin\Desktop\otus_program\.venv\Scripts\python.exe C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code\t8a_r3_ladder_onia.py --region $r --boot-from $d --bootstrap-of $j --merge-into $j --n-boot 100 --tag nominal 2>&1 | Tee-Object -FilePath "C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_work\boot_${r}.log"
  "DONE bootstrap $r exit=$LASTEXITCODE $(Get-Date -Format o)" | Out-File -Append -Encoding utf8 C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_work\watch_boot.log
}
"DONE all $(Get-Date -Format o)" | Out-File -Append -Encoding utf8 C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_work\watch_boot.log