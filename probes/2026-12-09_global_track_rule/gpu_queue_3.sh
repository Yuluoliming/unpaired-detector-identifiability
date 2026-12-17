#!/bin/bash
# Third GPU queue of 2026-12-09 (probe); replaces the two chains stopped at 02:43 before they had run anything
# (their gate asked for KP2 as restated, which the solver's stop rule does not promise; see gt_posterior_draws.py).
#   0  wait for the first queue (gpu_queue_after_worlds.sh) to finish
#   1  posterior draws: smoke, gate (KP1, KP2b, KP3), full size
#   2  templates of the held-out lines for the variants of the solve (gt_fields.npz), fits on the CPU
#   3  if the full draws passed the gate: smoke of the draws' templates and fits, then the real ones
# One GPU job at a time; every step waits until the GPU is free.
cd /c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-09_global_track_rule || exit 1
PY=../../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=gpu_queue_3.log
say() { echo "$(date +%H:%M:%S) $*" >> $LOG; }
wait_gpu() { n=0; while [ $n -lt 2 ]; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' \r'); if [ "$u" -lt 3000 ]; then n=$((n+1)); else n=0; fi; sleep 20; done; }
gate() { $PY -B -c "import json, sys; print(int(bool(json.load(open(sys.argv[1], encoding='utf-8'))['tests'].get('gate'))))" $1 2>/dev/null | tr -d '\r'; }
say "queue 3 started; waits for the first queue"
until grep -q "queue finished" gpu_queue_after_worlds.log 2>/dev/null; do sleep 30; done
wait_gpu
say "1 posterior draws, smoke"
rm -f gt_posterior_draws_smoke.json
NC_SMOKE=1 GT_NDRAW=3 $PY -B gt_posterior_draws.py > gt_posterior_draws_smoke.log 2>&1; say "   exit $? ; $(grep '^tests' gt_posterior_draws_smoke.log | cut -c1-420)"
DRAWS=0
if [ "$(gate gt_posterior_draws_smoke.json)" = "1" ]; then
  wait_gpu
  say "1 posterior draws, full size"
  $PY -B gt_posterior_draws.py > gt_posterior_draws.log 2>&1; say "   exit $? ; $(grep '^tests' gt_posterior_draws.log | cut -c1-420)"
  if [ "$(gate gt_posterior_draws.json)" = "1" ]; then DRAWS=1; else say "   the gate of the full draws is not met: step 3 will not run"; fi
else
  say "   the gate of the smoke is not met: the full draws are not started"
fi
wait_gpu
say "2 templates for the variants of the solve"
bash gt_post_templates.sh vars > gt_post_templates_vars.log 2>&1; say "   exit $? ; $(tail -1 gt_post_templates_vars.log)"
say "2 fits of the variants (CPU, background)"
( GT_POST_NAME=var NI_WORKERS=6 $PY -B gt_post_fit.py > gt_var_fit.log 2>&1; echo "$(date +%H:%M:%S)    fits of the variants: exit $?" >> $LOG ) &
if [ "$DRAWS" = "1" ]; then
  wait_gpu
  say "3 smoke: templates for two keys, then the fits"
  bash gt_post_templates.sh smoke > gt_post_templates_smoke.log 2>&1; R=$?; say "   templates exit $R"
  if [ $R -eq 0 ]; then
    GT_POST_SMOKE=1 NI_WORKERS=6 $PY -B gt_post_fit.py > gt_post_fit_smoke.log 2>&1; R=$?; say "   fits exit $R ; $(tail -1 gt_post_fit_smoke.log)"
  fi
  if [ $R -eq 0 ]; then
    wait_gpu
    say "3 real: templates for all draws"
    bash gt_post_templates.sh real > gt_post_templates_real.log 2>&1; R=$?; say "   exit $R ; $(tail -1 gt_post_templates_real.log)"
    if [ $R -eq 0 ]; then
      NI_WORKERS=6 $PY -B gt_post_fit.py > gt_post_fit.log 2>&1; say "   fits exit $? ; $(tail -1 gt_post_fit.log)"
    fi
  else
    say "   smoke failed: the real run is not started"
  fi
fi
wait
say "queue 3 finished"
