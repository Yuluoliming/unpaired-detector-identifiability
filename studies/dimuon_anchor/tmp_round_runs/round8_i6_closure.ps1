$ErrorActionPreference = "Continue"
$env:PYTHONPATH = "C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code"
$env:DIMUON_ANCHOR_DATA = "D:\otus_program_data\dimuon_anchor"
Set-Location "C:\Users\AhrixMarin\Desktop\otus_program"
foreach ($tag in "r8_fsr_s0","r8_fsr_s1","r8_fsr_s2") {
  if (-not (Test-Path "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_${tag}.pt")) { Write-Output "=== $tag missing, skip ==="; continue }
  Write-Output "=== $tag closure start $(Get-Date -Format o) ==="
  py -3.10 -u C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py --ckpt "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_${tag}.pt" --n-resample 120000 --kin-cap 16000000 --fsr-kernel C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_kernel_round8_nominal.json --out "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/${tag}_closure" *>> $env:TEMP\round8_i6_closure.log
  Write-Output "=== $tag exit $LASTEXITCODE $(Get-Date -Format o) ==="
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}