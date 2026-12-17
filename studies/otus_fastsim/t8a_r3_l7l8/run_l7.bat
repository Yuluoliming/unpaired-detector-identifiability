@echo off
cd /d C:\Users\AhrixMarin\Desktop\otus_program
"C:\Users\AhrixMarin\Desktop\otus_program\.venv\Scripts\python.exe" C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code\t8a_r3_l7_world_size.py --states jpsi psi2s --resume --out C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r3\L7_world_size.json > C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8\l7_run2.log 2>&1
exit /b %ERRORLEVEL%
