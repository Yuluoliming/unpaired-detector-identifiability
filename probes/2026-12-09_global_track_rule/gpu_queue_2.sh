#!/bin/bash
# Second GPU queue of 2026-12-09 (probe): after the first queue and the posterior draws,
#   A  templates of the held-out lines for the variants of the solve (gt_fields.npz), then the fits (CPU)
#   B  if the draws passed their known answers: smoke of the draws' templates and fits, then the real ones
# One GPU job at a time; every step waits until the GPU is free.
cd /c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-09_global_track_rule || exit 1
PY=../../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=gpu_queue_2.log
say() { echo "$(date +%H:%M:%S) $*" >> $LOG; }
wait_gpu() { n=0; while [ $n -lt 2 ]; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' \r'); if [ "$u" -lt 3000 ]; then n=$((n+1)); else n=0; fi; sleep 20; done; }
say "queue 2 started; waits for the first queue and for the draws"
until grep -q "queue finished" gpu_queue_after_worlds.log 2>/dev/null; do sleep 30; done
# the draws chain (another shell) starts when the first queue has finished: first its smoke, then, if the smoke's known
# answers pass, the full run.  Nothing of this queue may start before that chain has ended (one GPU job at a time).
T0=$(date +%s)
until grep -q "^tests" gt_posterior_draws_smoke.log 2>/dev/null; do
  if [ $(( $(date +%s) - T0 )) -gt 1200 ]; then say "the draws' smoke gave no tests line in 20 min"; break; fi
  sleep 20
done
sleep 90
if [ -f gt_posterior_draws.log ]; then
  T1=$(date +%s)
  until [ -f gt_posterior_draws.json ] && [ gt_posterior_draws.json -nt gt_posterior_draws.log ] && grep -q "^tests" gt_posterior_draws.log; do
    if [ $(( $(date +%s) - T1 )) -gt 2400 ]; then say "the draws' full run did not end in 40 min"; break; fi
    sleep 20
  done
  say "the draws' full run has ended"
else
  say "the draws' full run was not started (smoke failed or crashed)"
fi
wait_gpu
say "A templates for the variants of the solve"
bash gt_post_templates.sh vars > gt_post_templates_vars.log 2>&1; say "   exit $? ; $(tail -1 gt_post_templates_vars.log)"
say "A fits (CPU, background)"
( GT_POST_NAME=var NI_WORKERS=6 $PY -B gt_post_fit.py > gt_var_fit.log 2>&1; echo "$(date +%H:%M:%S)    fits of the variants: exit $?" >> $LOG ) &
if [ -f gt_fields_post.npz ] && [ -f gt_fields_post_smoke.npz ] && [ -f gt_posterior_draws.json ]; then
  OK=$($PY -B -c "import json; t = json.load(open('gt_posterior_draws.json', encoding='utf-8'))['tests']; print(int(all(t[k]['pass'] for k in ('KP1', 'KP2', 'KP3'))))" | tr -d '\r')
  if [ "$OK" = "1" ]; then
    wait_gpu
    say "B smoke: templates for two keys, then the fits"
    bash gt_post_templates.sh smoke > gt_post_templates_smoke.log 2>&1; R=$?; say "   templates exit $R"
    if [ $R -eq 0 ]; then
      GT_POST_SMOKE=1 NI_WORKERS=6 $PY -B gt_post_fit.py > gt_post_fit_smoke.log 2>&1; R=$?; say "   fits exit $R ; $(tail -1 gt_post_fit_smoke.log)"
    fi
    if [ $R -eq 0 ]; then
      wait_gpu
      say "B real: templates for all draws"
      bash gt_post_templates.sh real > gt_post_templates_real.log 2>&1; R=$?; say "   exit $R ; $(tail -1 gt_post_templates_real.log)"
      if [ $R -eq 0 ]; then
        NI_WORKERS=6 $PY -B gt_post_fit.py > gt_post_fit.log 2>&1; say "   fits exit $? ; $(tail -1 gt_post_fit.log)"
      fi
    else
      say "B smoke failed: the real run is not started"
    fi
  else
    say "the draws' known answers did not all pass: B is not run"
  fi
else
  say "no draws on disk: B is not run"
fi
wait
say "queue 2 finished"
