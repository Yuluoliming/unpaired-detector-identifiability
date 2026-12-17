$ErrorActionPreference = 'Continue'
Set-Location 'C:\Users\AhrixMarin\Desktop\otus_program'
$env:PYTHONIOENCODING = 'utf-8'
$flag = "D:\otus_program_data\otus_fastsim\priors\fsr_v1\DRIVER_DONE"
$deadline = (Get-Date).AddHours(4)
while (-not (Test-Path $flag)) {
  if ((Get-Date) -gt $deadline) { Write-Output 'TIMEOUT waiting for DRIVER_DONE'; exit 3 }
  Start-Sleep -Seconds 30
}
Write-Output ("DRIVER_DONE_SEEN " + (Get-Date).ToUniversalTime().ToString('o'))
py -3.10 C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4b_g3_merge.py --states ups1s
Write-Output ("MERGE_EXIT=" + $LASTEXITCODE)
py -3.10 C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4b_g5_selfcheck.py --states jpsi,psi2s,ups1s --out C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G5_fsr_selfcheck.json
Write-Output ("G5_EXIT=" + $LASTEXITCODE)
Write-Output 'CHAIN_DONE'
