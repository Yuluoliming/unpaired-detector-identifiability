$ErrorActionPreference = "Continue"
$env:PYTHONPATH = "C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code"
$env:DIMUON_ANCHOR_DATA = "D:\otus_program_data\dimuon_anchor"
Set-Location "C:\Users\AhrixMarin\Desktop\otus_program"
py -3.10 -u C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/rerun_same_estimator.py --ckpt C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_r8_fsr_s1.pt --hist-validation C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/r8_fsr_s1_closure/hist_validation.json --fsr-kernel C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_kernel_round8_nominal.json --n-resample 120000 --out C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/r8_fsr_s1_soft_closure.json *> $env:TEMP\round8_i6_soft_s1.log
exit $LASTEXITCODE