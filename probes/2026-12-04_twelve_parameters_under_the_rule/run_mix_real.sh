#!/bin/bash
# The real chain of 2026-12-04 for the signed opening angle: the model pass split by ordering, the comparison, the
# table, and the three J/psi tables that use it.  One GPU job at a time.
cd /c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-04_twelve_parameters_under_the_rule
PY=/c/Users/AhrixMarin/Desktop/otus_program/.venv/Scripts/python.exe
export TP_MODE=real
TP_ORD=model $PY -B tp_ordering.py > log_ordering_model.txt 2>&1 || exit 1
TP_ORD=read $PY -B tp_ordering.py > log_ordering_read.txt 2>&1 || exit 2
TP_ORD=kin $PY -B tp_ordering.py > log_ordering_kin.txt 2>&1 || exit 3
TP_ORD=dtab $PY -B tp_ordering.py > log_dtab.txt 2>&1 || exit 4
for V in mix mix2 mixs; do
  TP_WHAT=J TP_VARIANT=$V $PY -B tp_build.py > log_build_J_$V.txt 2>&1 || exit 5
done
echo done
