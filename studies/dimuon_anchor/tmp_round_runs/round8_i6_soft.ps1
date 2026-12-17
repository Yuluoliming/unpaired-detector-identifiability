$ErrorActionPreference = "Continue"
$env:PYTHONPATH = "C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code"
$env:DIMUON_ANCHOR_DATA = "D:\otus_program_data\dimuon_anchor"
Set-Location "C:\Users\AhrixMarin\Desktop\otus_program"
foreach ($tag in "r8_fsr_s0","r8_fsr_s1","r8_fsr_s2") {
  $hist = "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/${tag}_closure/hist_validation.json"
  if (-not (Test-Path $hist)) { Write-Output "=== $tag hist missing, skip ==="; continue }
  Write-Output "=== $tag soft start $(Get-Date -Format o) ==="
  py -3.10 -u C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/rerun_same_estimator.py --ckpt "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_${tag}.pt" --hist-validation $hist --fsr-kernel C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_kernel_round8_nominal.json --n-resample 120000 --out "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/${tag}_soft_closure.json" *>> $env:TEMP\round8_i6_soft.log
  Write-Output "=== $tag soft exit $LASTEXITCODE $(Get-Date -Format o) ==="
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}