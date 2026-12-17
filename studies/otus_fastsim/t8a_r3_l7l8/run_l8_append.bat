@echo off
cd /d C:\Users\AhrixMarin\Desktop\otus_program
set PYTHONUNBUFFERED=1
C:\Users\AhrixMarin\Desktop\otus_program\.venv\Scripts\python.exe -u C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code\t8a_r3_l8_fsroff_world.py --states psi2s,ups1s --append --n-boot 100 > C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8\l8_append.log 2>&1
echo EXIT=%ERRORLEVEL% >> C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8\l8_append.log
