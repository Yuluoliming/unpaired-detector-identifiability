$ErrorActionPreference = "Continue"
$env:PYTHONPATH = "C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code"
$env:DIMUON_ANCHOR_DATA = "D:\otus_program_data\dimuon_anchor"
Set-Location 'C:\Users\AhrixMarin\Desktop\otus_program'
foreach ($s in 0,1,2) {
  $tag = "r8_fsr_s$s"
  Write-Output "=== seed $s tag $tag start $(Get-Date -Format o) ==="
  py -3.10 -u C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py --regions jpsi --steps 700 --n-pairs 200000 `
    --components 2 --sig-hi-a 0.06 --sig-hi-bc 0.01 --ftail 0.06 --mu-err 0.045 `
    --w-mean 200 --mean-limit-bc 0.002 --seed $s --tag $tag `
    --truth-source data --fsr-kernel C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_kernel_round8_nominal.json *>> $env:TEMP\round8_i6_train.log
  Write-Output "=== seed $s exit $LASTEXITCODE $(Get-Date -Format o) ==="
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}