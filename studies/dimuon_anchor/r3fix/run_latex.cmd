@echo off
cd /d C:\Users\AhrixMarin\Desktop\otus_rebirth
latexmk -pdf -interaction=nonstopmode C:\Users\AhrixMarin\Desktop\otus_program\paper\dimuon_anchor\paper\main.tex > C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\r3fix\latex.log 2>&1
echo EXIT=%ERRORLEVEL% >> C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\r3fix\latex.log
