$ErrorActionPreference = 'Stop'
$env:PYTHONPATH = 'repo\src;code'
$py = (Resolve-Path 'C:\Users\AhrixMarin\Desktop\otus_program\.venv\Scripts\python.exe').Path
$log = 'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_work\boot_seq.log'
function Log($m) { "$m $(Get-Date -Format o)" | Out-File -Append -Encoding utf8 $log }
foreach ($r in @('psi2s','jpsi','ups')) {
  while ($true) {
    $os = Get-CimInstance Win32_OperatingSystem
    $free = $os.FreeVirtualMemory/1MB
    if ($free -gt 8) { break }
    Log "WAITMEM $r freeCommitGB=$([math]::Round($free,2))"
    Start-Sleep -Seconds 60
  }
  Log "START $r"
  & $py C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code\t8a_r3_ladder_onia.py --region $r --boot-from "C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_work\diag_${r}_nominal.npz" --bootstrap-of "C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r3\Y4_ladder_${r}_nominal.json" --merge-into "C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r3\Y4_ladder_${r}_nominal.json" --n-boot 100 --tag nominal 2>&1 | Tee-Object -FilePath "C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_work\boot_${r}.log"
  Log "DONE $r exit=$LASTEXITCODE"
}
Log 'DONE all'