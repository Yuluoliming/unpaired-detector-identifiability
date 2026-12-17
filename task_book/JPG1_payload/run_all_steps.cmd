@echo off
rem JPG1 rerun: the steps of the JPG1 task book, one after another, in the foreground.
rem Run by Ziqing in a terminal (2026-11-25): the DeepSeek executor cannot start WSL.
rem Same four payload files, same commands as the task book; only the output folder differs.
rem usage: run_all_steps.cmd [name of the output folder under studies; default JPG1-r]
rem Stops at the first step that fails, writes the closing block, and never writes into an existing folder:
rem an attempt that was interrupted keeps its folder as the record, and the next attempt takes a new name.
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
set "NAME=%~1"
if "%NAME%"=="" set "NAME=JPG1-r"
set "ROOT=C:\Users\AhrixMarin\Desktop\otus_program"
set "OUT=%ROOT%\studies\%NAME%"
set "DATA=D:\otus_program_data\JPG1"
set "PAYLOAD=%ROOT%\task_book\JPG1_payload"
set "PY=%ROOT%\.venv\Scripts\python.exe"
set "STEPS=S1 smoke G_01 G_02 G_03 G_04 G_05 G_06 G_07 G_08 G_09 G_10 G_11 G_12 G_13 G_14 G_15 G_16 G_17 G_18 G_19 G_20 G_21 G_22 G_23 G_24 G_25 G_26 G_27 G_28 G_29 G_30 merge"

if exist "%OUT%" goto exists_out
if exist "%DATA%" goto exists_data
mkdir "%OUT%"
if errorlevel 1 goto no_out
for %%f in (jpg1.py jpsi_gen_v2.cc run_jobs.sh set_443_e8_min8_pow5_ref20.txt) do (
  copy /b "%PAYLOAD%\%%f" "%OUT%\%%f" >nul
  if errorlevel 1 goto no_copy
)
echo [!time!] output folder: %OUT%
echo [!time!] about 2.3 hours. Keep this window open. Do not press Ctrl+C.
for %%s in (%STEPS%) do (
  echo [!time!] step %%s
  "%PY%" -B "%OUT%\jpg1.py" --step %%s
  if errorlevel 1 goto failed
)
"%PY%" -B "%OUT%\jpg1.py" --step S5
echo [!time!] ALL STEPS DONE
exit /b 0

:failed
echo [!time!] A STEP FAILED. Writing the closing block and stopping. Do not run this script again.
"%PY%" -B "%OUT%\jpg1.py" --step S5
exit /b 1

:exists_out
echo STOP: the output folder exists already: %OUT%
echo       Nothing was changed. To start a new attempt give a new name, for example: run_all_steps.cmd JPG1-r2
exit /b 1

:exists_data
echo STOP: the data folder exists already: %DATA%
echo       An earlier attempt wrote data. Do not start again; ask first.
exit /b 1

:no_out
echo STOP: cannot create %OUT%
exit /b 1

:no_copy
echo STOP: cannot copy the payload files
exit /b 1
