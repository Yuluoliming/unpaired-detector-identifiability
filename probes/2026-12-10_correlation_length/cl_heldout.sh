#!/bin/bash
# The held-out readings (delta, s of psi(2S) and the Upsilon lines) at the correlation lengths next to 0.25.
# PROBE; GPU for the templates, CPU for the fits; my check (Fable), no second implementation; data readings are not results.
#
# Why: the row "correlation length" of section 9 of the candidate text needs the move of the G4 quantities too.
# How: nothing new is computed by new code.  Templates of the held-out lines by interp/gi_model.py (unchanged) for
#      the three field vectors of cl_neighbours.py (0.25 stored under the key main_n2p0, 0.354, 0.177), then the
#      spectrum fits by gt_post_fit.py (unchanged), which reports every key as a shift against main_n2p0.
#      New files only: interp/gi_<line>_cl_<key>.npz/json, interp/post_logs/gi_model_cl_*, gt_cl_fit.json (in the
#      folder of 2026-12-09, where the two scripts write), and cl_heldout_fit.log here.
# Known answer (the script's own KF1): the key main_n2p0, rebuilt, reproduces interp/gi_fit_results_p1.json
#      (|delta| within 1e-3 [1e-4], |s| within 1e-5, every cell).
# Predictions (written 2026-12-10 before the run; probability):
#   PH1 (0.7)  Upsilon, combined, all same-sign pairs: each neighbour moves delta by less than 0.08 [1e-4] and s by
#              less than 0.0015 in absolute value (the posterior's spread is 0.157 and 0.0014).
#   PH2 (0.6)  psi(2S), six cells combined: delta moves by less than 0.10 and s by less than 0.002.
#   PH3 (0.6)  the Upsilon's s moves up at 0.354 and down at 0.177 (K of the inner eta bins is 0.0725, 0.0734, 0.0747
#              at 0.354, 0.25, 0.177; a smaller K makes the template narrower).
# usage: bash cl_heldout.sh      (run when the GPU is free)
HERE=/c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-10_correlation_length
GT=/c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-09_global_track_rule
FIELDS=C:/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-10_correlation_length/cl_fields_for_templates.npz
cd $GT/interp || exit 1
PY=../../../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
echo "$(date +%H:%M:%S) templates ; GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
for K in main_n2p0 ell0p354 ell0p177; do
  for L in Y1S Y2S Y3S psi2S; do
    GI_LINE=$L GI_MODE=real GI_TAG=_cl_$K GI_FIELDS=$FIELDS GI_KEY=$K $PY -B gi_model.py > post_logs/gi_model_cl_${K}_${L}_real.log 2>&1 \
      || { echo "$(date +%H:%M:%S) FAILED key $K line $L (see interp/post_logs)"; exit 1; }
  done
  echo "$(date +%H:%M:%S) $K done"
done
cd $GT || exit 1
PY=../../.venv/Scripts/python.exe
echo "$(date +%H:%M:%S) fits"
GT_POST_NAME=cl GT_POST_FIELDS=$FIELDS $PY -B gt_post_fit.py > $HERE/cl_heldout_fit.log 2>&1
echo "exit $? fits ; $(date +%H:%M:%S)"
tail -16 $HERE/cl_heldout_fit.log | cut -c1-400
