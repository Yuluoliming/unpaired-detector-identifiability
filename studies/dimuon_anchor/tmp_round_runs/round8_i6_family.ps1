$ErrorActionPreference = "Continue"
$env:PYTHONPATH = "C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code"
$env:DIMUON_ANCHOR_DATA = "D:\otus_program_data\dimuon_anchor"
Set-Location "C:\Users\AhrixMarin\Desktop\otus_program"
py -3.10 -u C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/rochester_baseline_matched.py --seeds 11,12,13,14,15 --maxiter 500 --n-truth 60000 --fsr-kernel C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_kernel_round8_nominal.json --out C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_family_round8_nominal.json *>> $env:TEMP\round8_i6_family.log
Write-Output "=== family exit $LASTEXITCODE $(Get-Date -Format o) ==="
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
