#!/bin/bash
# The tables expanded at c = s = 0 (a, kappa, d, eps of Vf), the layer with that model's share.
cd /c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-04_twelve_parameters_under_the_rule
PY=/c/Users/AhrixMarin/Desktop/otus_program/.venv/Scripts/python.exe
D=C:/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-04_twelve_parameters_under_the_rule
export TP_MODE=real
set -e
TP_TREF=theta_ref_cs0.json TP_WHAT=J TP_VARIANT=mix TP_DTABLE=tp_dtable_ref2.json TP_OUT=_cs0 $PY -B tp_build.py > log_build_J_mix_cs0.txt 2>&1
TP_TREF=theta_ref_cs0.json TP_WHAT=Z TP_VARIANT=term TP_OUT=_cs0 $PY -B tp_build.py > log_build_Z_term_cs0.txt 2>&1
$PY -B tp_layer.py "all_cs0:$D/tables_J_mix_cs0/tp_fshare.npz" > log_layer_all_cs0.txt 2>&1
echo "cs0 tables done $(date +%H:%M:%S)"
