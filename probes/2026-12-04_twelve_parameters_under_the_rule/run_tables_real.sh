#!/bin/bash
# the four real tables, one after the other (one GPU job at a time)
cd /c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-04_twelve_parameters_under_the_rule
PY=/c/Users/AhrixMarin/Desktop/otus_program/.venv/Scripts/python.exe
for job in "J both" "Z term" "J pass" "J term"; do
  set -- $job
  TP_MODE=real TP_WHAT=$1 TP_VARIANT=$2 $PY -B tp_build.py > log_build_$1_$2.txt 2>&1
  echo "$job exit $?"
done
