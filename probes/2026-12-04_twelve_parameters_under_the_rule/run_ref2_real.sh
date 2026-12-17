#!/bin/bash
# The re-expansion near the new solution, real sizes (GPU, with three short CPU steps in between).
#   1 closure of configuration Ve (tables expanded at the first point)                       -> tp_closure_Ve.json
#   2 the split model pass at theta_ref' and the opening-angle table (bands scaled; B from layer_all_m), and the
#     control table from the bands as they are
#   3 the J/psi table "mix" and the Z table "term" at theta_ref'; the layer with that model's share; the fit Vf;
#     its closure                                                                              -> tp_closure_Vf.json
#   4 control: the J/psi table with the unscaled-band table; the fit Vfu
cd /c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-04_twelve_parameters_under_the_rule
PY=/c/Users/AhrixMarin/Desktop/otus_program/.venv/Scripts/python.exe
D=C:/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-04_twelve_parameters_under_the_rule
export TP_MODE=real
set -e
TP_WHAT=closure TP_SOL=kbase4_Ve.json $PY -B tp_build.py > log_closure_Ve.txt 2>&1
echo "closure Ve done $(date +%H:%M:%S)"
TP_TREF=theta_ref2.json TP_ORD=model TP_ORD_MOD=_ref2 $PY -B tp_ordering.py > log_ordering_model_ref2.txt 2>&1
TP_ORD=dtab TP_ORD_MOD=_ref2 TP_ORD_LAYER=layer_all_m TP_ORD_OUT=_ref2 $PY -B tp_ordering.py > log_dtab_ref2.txt 2>&1
TP_ORD=dtab TP_ORD_MOD=_ref2 TP_ORD_LAYER=layer_all_m TP_ORD_OUT=_ref2u TP_DSCALE=0 $PY -B tp_ordering.py > log_dtab_ref2u.txt 2>&1
echo "tables in D done $(date +%H:%M:%S)"
TP_TREF=theta_ref2.json TP_WHAT=J TP_VARIANT=mix TP_DTABLE=tp_dtable_ref2.json TP_OUT=_ref2 $PY -B tp_build.py > log_build_J_mix_ref2.txt 2>&1
echo "J table done $(date +%H:%M:%S)"
TP_TREF=theta_ref2.json TP_WHAT=Z TP_VARIANT=term TP_OUT=_ref2 $PY -B tp_build.py > log_build_Z_term_ref2.txt 2>&1
echo "Z table done $(date +%H:%M:%S)"
$PY -B tp_layer.py "all_r:$D/tables_J_mix_ref2/tp_fshare.npz" > log_layer_all_r.txt 2>&1
TP_FIT=Vf $PY -B kbase4.py > log_kbase4_Vf.txt 2>&1
echo "fit Vf done $(date +%H:%M:%S)"
TP_WHAT=closure TP_SOL=kbase4_Vf.json $PY -B tp_build.py > log_closure_Vf.txt 2>&1
echo "closure Vf done $(date +%H:%M:%S)"
TP_TREF=theta_ref2.json TP_WHAT=J TP_VARIANT=mix TP_DTABLE=tp_dtable_ref2u.json TP_OUT=_ref2u $PY -B tp_build.py > log_build_J_mix_ref2u.txt 2>&1
TP_FIT=Vfu $PY -B kbase4.py > log_kbase4_Vfu.txt 2>&1
echo "real chain done $(date +%H:%M:%S)"
