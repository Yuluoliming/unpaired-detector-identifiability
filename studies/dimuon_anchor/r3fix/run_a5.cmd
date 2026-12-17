@echo off
cd /d C:\Users\AhrixMarin\Desktop\otus_rebirth
for %%S in (1 2 3) do (
  echo === seed %%S start %DATE% %TIME% ===
  py -3.10 C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code\ml\same_estimator_retrain.py --stage all --steps 1200 --n-pairs 1000000 --seed %%S --tag seA_v1_s%%S > C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\r3fix\a5_s%%S.log 2>&1
  if errorlevel 1 ( echo SEED %%S FAILED & exit /b 1 )
  copy /Y C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results\ml\same_estimator_retrain.json C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results\ml\same_estimator_retrain_seA_v1_s%%S.json >nul
  echo === seed %%S done %DATE% %TIME% ===
)
echo ALL_DONE