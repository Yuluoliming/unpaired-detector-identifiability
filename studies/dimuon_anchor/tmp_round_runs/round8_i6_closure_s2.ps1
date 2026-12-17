$ErrorActionPreference = "Continue"
$env:PYTHONPATH = "C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code"
$env:DIMUON_ANCHOR_DATA = "D:\otus_program_data\dimuon_anchor"
Set-Location "C:\Users\AhrixMarin\Desktop\otus_program"
py -3.10 -u C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py --ckpt C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_r8_fsr_s2.pt --n-resample 120000 --kin-cap 16000000 --fsr-kernel C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_kernel_round8_nominal.json --out C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/r8_fsr_s2_closure *>> $env:TEMP\round8_i6_closure_s2.log
exit $LASTEXITCODE