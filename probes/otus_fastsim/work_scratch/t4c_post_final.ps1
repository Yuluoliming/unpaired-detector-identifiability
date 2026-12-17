$ErrorActionPreference = "Stop"
Set-Location "C:\Users\AhrixMarin\Desktop\otus_program"
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force -Path "D:\otus_program_data\otus_fastsim\priors\biased_v1\fulldata" | Out-Null
Get-ChildItem "D:\otus_program_data\otus_fastsim\priors\biased_v1\*_biased_v1_manifest.json" | ForEach-Object { Copy-Item $_.FullName ("D:\otus_program_data\otus_fastsim\priors\biased_v1\fulldata\" + $_.Name) -Force }
Get-ChildItem "D:\otus_program_data\otus_fastsim\priors\biased_v1\fulldata\*_manifest.json" | ForEach-Object { Write-Output ("FULL_MANIFEST_COPIED " + $_.Name) }
& py -3.10 C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4c_k4_merge.py --complete-only
Write-Output ("MERGE_EXIT=" + $LASTEXITCODE)
& py -3.10 C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4c_verify_merges.py
Write-Output ("VERIFY_EXIT=" + $LASTEXITCODE)
Write-Output ("POST_DONE " + (Get-Date).ToString("s"))