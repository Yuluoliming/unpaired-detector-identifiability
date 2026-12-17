$ErrorActionPreference = "Stop"
Set-Location "C:\Users\AhrixMarin\Desktop\otus_program"
$env:PYTHONIOENCODING = "utf-8"
$target = [datetime]::Parse("2026-11-06T22:00:00")   # 2026-11-07T06:00:00Z, local PST
Write-Output ("INTERIM_WAIT_START now=" + (Get-Date).ToString("s"))
while ([datetime]::Now -lt $target) { Start-Sleep -Seconds 20 }
Write-Output ("INTERIM_START now=" + (Get-Date).ToString("s"))
& py -3.10 C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4c_k4_merge.py --complete-only --suffix _interim
Write-Output ("INTERIM_EXIT=" + $LASTEXITCODE)
