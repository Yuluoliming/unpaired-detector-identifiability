#!/bin/bash
# After the nine field solves of gt_run.py: the residual dump (about a minute on the GPU), then the smoke of the
# validation worlds on the small pools.  One GPU job at a time; nothing here starts before the solve has ended.
cd "$(dirname "$0")" || exit 2
PY=../../.venv/Scripts/python.exe
GT=../2026-12-09_global_track_rule
LOG=after_solve.log
echo "$(date '+%F %T') waiting for the field solve to end" > "$LOG"
until grep -q "full run exit" "$GT/run_when_gpu_free.log" 2>/dev/null; do sleep 20; done
grep "full run exit" "$GT/run_when_gpu_free.log" >> "$LOG"
grep -q "full run exit 0" "$GT/run_when_gpu_free.log" || { echo "the solve did not end cleanly: stopping" >> "$LOG"; exit 3; }
( cd "$GT" && PYTHONIOENCODING=utf-8 ../../.venv/Scripts/python.exe -B gt_resid.py > gt_resid.log 2>&1 )
echo "$(date '+%F %T') residual dump exit $? ; $(tail -1 "$GT/gt_resid.log" | cut -c1-200)" >> "$LOG"
NC_SMOKE=1 VP_NREP=2 PYTHONIOENCODING=utf-8 "$PY" -B vp_worlds.py > vp_worlds_smoke.log 2>&1
echo "$(date '+%F %T') smoke of the validation worlds exit $?" >> "$LOG"
grep '^tests: ' vp_worlds_smoke.log | cut -c1-1500 >> "$LOG"
