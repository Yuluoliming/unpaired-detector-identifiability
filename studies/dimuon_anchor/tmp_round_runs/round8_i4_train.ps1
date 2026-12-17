$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code"
$env:DIMUON_ANCHOR_DATA = "D:\otus_program_data\dimuon_anchor"
Set-Location 'C:\Users\AhrixMarin\Desktop\otus_program'
foreach ($s in 0,1,2) {
  $tag = "r8_qed_s$s"
  Write-Output "=== seed $s tag $tag start $(Get-Date -Format o) ==="
  py -3.10 -u C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py --regions jpsi --steps 700 --n-pairs 200000 `
    --components 2 --sig-hi-a 0.06 --sig-hi-bc 0.01 --ftail 0.06 --mu-err 0.045 `
    --w-mean 200 --mean-limit-bc 0.002 --seed $s --tag $tag `
    --truth-source prior_rw --prior-npz D:/otus_program_data/dimuon_anchor/zpriors/dimuon_zprior_qed.npz `
    --prior-fiducial --prior-out-of-grid drop --sim-out-of-grid drop --rw-grid legacy *>> $env:TEMP\round8_i4_train.log
  Write-Output "=== seed $s exit $LASTEXITCODE $(Get-Date -Format o) ==="
}