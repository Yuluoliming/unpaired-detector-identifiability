#!/bin/bash
# Gauss-Newton on the expansion point: the tables re-expanded at the full solution of the fit before, at most
# twice (k = 3, 4), stopping when the closure as it is holds to 0.3 data errors (rule and predictions PG1 to PG3
# in kbase4.py's docstring).  The opening-angle table stays tp_dtable_ref2.json.  Before the loop: the control
# with c, s held at the expansion point on configuration Vf (CPU).
cd /c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-04_twelve_parameters_under_the_rule
PY=/c/Users/AhrixMarin/Desktop/otus_program/.venv/Scripts/python.exe
D=C:/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-04_twelve_parameters_under_the_rule
export TP_MODE=real
set -e
# (the control with c, s held on Vf was run by hand before this chain: log_kbase4_Vfh.txt)

prev=Vf
for k in 3 4; do
  if $PY -B tp_gn.py closed $prev; then echo "self-consistent at $prev"; break; fi
  $PY -B tp_gn.py ref $prev $k
  TP_TREF=theta_ref$k.json TP_WHAT=J TP_VARIANT=mix TP_DTABLE=tp_dtable_ref2.json TP_OUT=_ref$k $PY -B tp_build.py > log_build_J_mix_ref$k.txt 2>&1
  TP_TREF=theta_ref$k.json TP_WHAT=Z TP_VARIANT=term TP_OUT=_ref$k $PY -B tp_build.py > log_build_Z_term_ref$k.txt 2>&1
  $PY -B tp_layer.py "all_r$k:$D/tables_J_mix_ref$k/tp_fshare.npz" > log_layer_all_r$k.txt 2>&1
  TP_FIT=Vg$k $PY -B kbase4.py > log_kbase4_Vg$k.txt 2>&1
  TP_WHAT=closure TP_SOL=kbase4_Vg$k.json $PY -B tp_build.py > log_closure_Vg$k.txt 2>&1
  echo "iteration $k done $(date +%H:%M:%S)"
  prev=Vg$k
done
$PY -B tp_gn.py closed $prev || echo "not self-consistent after the last iteration ($prev)"
echo "gn chain done $(date +%H:%M:%S)"
