$ErrorActionPreference = "Stop"
Set-Location "C:\Users\AhrixMarin\Desktop\otus_program"
$env:PYTHONIOENCODING = "utf-8"
$stop = "D:\otus_program_data\otus_fastsim\priors\biased_v1\stopped.txt"
$deadline = Get-Content "D:\otus_program_data\otus_fastsim\priors\biased_v1\deadline.txt" -Raw
Write-Output ("FINAL_CHAIN_WAIT now=" + (Get-Date).ToString("s") + " deadline_epoch=" + $deadline.Trim())
$t0 = Get-Date
while (-not (Test-Path $stop)) {
  Start-Sleep -Seconds 60
  if (((Get-Date) - $t0).TotalHours -gt 9) { Write-Output "FINAL_CHAIN_TIMEOUT"; break }
}
Write-Output ("STOP_SEEN now=" + (Get-Date).ToString("s"))
Start-Sleep -Seconds 30
& py -3.10 C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4c_k4_merge.py
Write-Output ("MERGE_EXIT=" + $LASTEXITCODE)
& py -3.10 C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4c_k1_parse.py
Write-Output ("K1PARSE_EXIT=" + $LASTEXITCODE)
Write-Output ("FINAL_DONE now=" + (Get-Date).ToString("s"))
