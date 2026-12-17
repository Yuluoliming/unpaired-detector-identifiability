#!/bin/bash
# The quadratic form in (c_g0, s_g0, c_g1, s_g1) around the tables expanded at c = s = 0: smoke first (its own
# smoke tables and seeds), then the real pass if the smoke's KQ1 holds.
cd /c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-04_twelve_parameters_under_the_rule
PY=/c/Users/AhrixMarin/Desktop/otus_program/.venv/Scripts/python.exe
D=C:/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-04_twelve_parameters_under_the_rule
set -e
export TP_MODE=smoke
TP_TREF=theta_ref_cs0.json TP_WHAT=J TP_VARIANT=mix TP_DTABLE=tp_dtable_ref2_smoke.json TP_OUT=_cs0 $PY -B tp_build.py > log_build_J_mix_cs0_smoke.txt 2>&1
TP_TREF=theta_ref_cs0.json TP_WHAT=Z TP_VARIANT=term TP_OUT=_cs0 $PY -B tp_build.py > log_build_Z_term_cs0_smoke.txt 2>&1
TP_WHAT=quad TP_QJ=$D/tables_J_mix_cs0 TP_QZ=$D/tables_Z_term_cs0 TP_DW=$D/kbase4_Vf.json TP_OUT=_cs0 $PY -B tp_build.py > log_quad_cs0_smoke.txt 2>&1
tail -n 1 log_quad_cs0_smoke.txt
grep -q 'KQ1 {"largest_relative_difference": [0-9.e-]*, "largest_charge_difference": [0-9.e-]*, "pass": true}' log_quad_cs0_smoke.txt || { echo "smoke KQ1 failed: stop"; exit 1; }
echo "smoke done $(date +%H:%M:%S)"
export TP_MODE=real
TP_WHAT=quad TP_QJ=$D/tables_J_mix_cs0 TP_QZ=$D/tables_Z_term_cs0 TP_DW=$D/kbase4_Vf.json TP_OUT=_cs0 $PY -B tp_build.py > log_quad_cs0.txt 2>&1
tail -n 1 log_quad_cs0.txt
echo "quad done $(date +%H:%M:%S)"
