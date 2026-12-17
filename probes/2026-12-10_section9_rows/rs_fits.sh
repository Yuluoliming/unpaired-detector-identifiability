#!/bin/bash
# CPU part of the rows "J/psi spectrum weight" and "event selection": the spectrum fits.  Run after rs_queue.sh.
#   a  gt_post_fit.py (unchanged) on the stored histograms for every key of rs_fields_for_templates.npz: shifts against
#      main_n2p0; its own KF1: main_n2p0 rebuilt reproduces interp/gi_fit_results_p1.json   -> ../2026-12-09_global_track_rule/gt_rs_fit.json
#   b  ev_fit_b.py: the histograms of the neighbour selection with the templates of evg2      -> ../2026-12-10_row_event_selection/ev_fit_b.json
HERE=/c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-10_section9_rows
GT=/c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-09_global_track_rule
EV=/c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-10_row_event_selection
FIELDS=C:/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-10_section9_rows/rs_fields_for_templates.npz
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1
cd $HERE || exit 1
grep -q "GPU part finished" rs_queue.log || { echo "the GPU part did not finish"; exit 1; }
( cd $GT && GT_POST_NAME=rs GT_POST_FIELDS=$FIELDS NI_WORKERS=6 ../../.venv/Scripts/python.exe -B gt_post_fit.py > $HERE/rs_heldout_fit.log 2>&1 )
echo "$(date +%H:%M:%S) fits a: exit $? ; $(tail -1 rs_heldout_fit.log | cut -c1-400)" >> rs_queue.log
( cd $EV && NI_WORKERS=6 ../../.venv/Scripts/python.exe -B ev_fit_b.py > ev_fit_b.log 2>&1 )
echo "$(date +%H:%M:%S) fits b: exit $? ; $(grep '^KE7' $EV/ev_fit_b.log | cut -c1-300)" >> rs_queue.log
