$ErrorActionPreference='Continue'
$env:PYTHONPATH=''
$env:DIMUON_ANCHOR_DATA='D:/otus_program_data/dimuon_anchor'
foreach ($s in 0,1,2) {
  py -3.10 -u C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py --ckpt C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_r8_noqed_s$s.pt --n-resample 120000 --kin-cap 16000000 --out C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/r8_noqed_s${s}_closure *>> $env:TEMP/round8_i3_closure.log
  if ($LASTEXITCODE -ne 0) { "seed $s FAILED $LASTEXITCODE" } else { "seed $s done" }
}