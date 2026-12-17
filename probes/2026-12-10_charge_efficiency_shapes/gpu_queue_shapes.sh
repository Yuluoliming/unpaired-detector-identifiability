#!/bin/bash
# The five closed worlds of qe_run.py, one after another on the GPU (one GPU job at a time).
# First the known answer (the slope of 2026-12-09 through the new subclasses and the new solver), then the two new shapes.
cd /c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-10_charge_efficiency_shapes || exit 1
PY=../../.venv/Scripts/python.exe
for job in "slope 0.0315" "step 0.018" "step 0.054" "endcap 0.0315" "endcap 0.07"; do
  set -- $job
  echo "$(date +%H:%M:%S) start $1 $2 ; GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  QE_SHAPE=$1 QE_AMP=$2 PYTHONIOENCODING=utf-8 $PY -B qe_run.py > qe_run_$1_$2.log 2>&1
  echo "$(date +%H:%M:%S) exit $? $1 $2"
  tail -3 qe_run_$1_$2.log | cut -c1-600
done
echo "$(date +%H:%M:%S) queue done"
