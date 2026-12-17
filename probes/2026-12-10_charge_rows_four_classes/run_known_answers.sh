#!/bin/bash
# Known answers on the full pools (GPU), in order; each step writes its own log.
cd "$(dirname "$0")"
PY=../../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
$PY -B qf_run.py --ka > log_ka_main.txt 2>&1; echo "ka exit $?"
$PY -B qf_run.py --block 2 --prior present --worlds slope:0.0315 --nrep 0 --no-without > log_kp5a.txt 2>&1; echo "kp5a exit $?"
$PY -B qf_run.py --block 2 --prior C --worlds slope:0.0315 --nrep 0 --no-without > log_kp5b.txt 2>&1; echo "kp5b exit $?"
