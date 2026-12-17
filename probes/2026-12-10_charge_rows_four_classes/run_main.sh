#!/bin/bash
# The closed worlds of this folder on the full pools (GPU), one after another; every world is dumped when it is done.
cd "$(dirname "$0")"
PY=../../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
$PY -B qf_run.py --worlds Q1,Q2,slope:0.0315,slope:0.07,endcap:0.0315,endcap:0.07,step40:0.018,step40:0.054,step45:0.018,step45:0.054,step35:0.018,neg_step40:0.054 > log_main_shapes.txt 2>&1; echo "shapes exit $?"
$PY -B qf_run.py --worlds Q0 --no-without > log_main_null.txt 2>&1; echo "null exit $?"
$PY -B qf_run.py --cfg tauT0.5 --worlds Q1 --no-without > log_ctl_tauT0.5.txt 2>&1; echo "tauT0.5 exit $?"
$PY -B qf_run.py --cfg tauT2 --worlds Q1 --no-without > log_ctl_tauT2.txt 2>&1; echo "tauT2 exit $?"
$PY -B qf_run.py --cfg T10 --worlds Q1,step40:0.054 --nrep 0 --no-without > log_ctl_T10.txt 2>&1; echo "T10 exit $?"
$PY -B qf_run.py --cfg T14 --worlds Q1,step40:0.054 --nrep 0 --no-without > log_ctl_T14.txt 2>&1; echo "T14 exit $?"
date > run_main.done
