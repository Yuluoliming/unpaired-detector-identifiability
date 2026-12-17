#!/bin/bash
# Sixth GPU queue of 2026-12-09 (probe): the iteration history of the solve main_n2.0 (gt_run_history.py).
#   0  wait for queue 5 to finish
#   1  smoke (KH1 against gt_run_smoke.json must pass)
#   2  full size
cd /c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-09_global_track_rule || exit 1
PY=../../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=gpu_queue_6.log
Q5=../2026-12-09_charge_rows_in_the_chain/gpu_queue_5.log
say() { echo "$(date +%H:%M:%S) $*" >> $LOG; }
wait_gpu() { n=0; while [ $n -lt 2 ]; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' \r'); if [ "$u" -lt 3000 ]; then n=$((n+1)); else n=0; fi; sleep 20; done; }
passed() { $PY -B -c "import json, sys; t = json.load(open(sys.argv[1], encoding='utf-8'))['tests']; print(int(all(bool(t[k].get('pass', True)) for k in sys.argv[2:])))" "$@" 2>/dev/null | tr -d '\r'; }
say "queue 6 started; waits for queue 5"
until grep -q "queue 5 finished" $Q5 2>/dev/null; do sleep 30; done
wait_gpu
say "1 smoke"
rm -f gt_run_history_smoke.json
NC_SMOKE=1 $PY -B gt_run_history.py > gt_run_history_smoke.log 2>&1; R=$?
say "   exit $R ; $(grep '^tests' gt_run_history_smoke.log | cut -c1-500)"
if [ $R -ne 0 ] || [ "$(passed gt_run_history_smoke.json KH1)" != "1" ]; then say "   smoke failed or KH1 did not pass: stopping"; say "queue 6 finished"; exit 1; fi
wait_gpu
say "2 full size"
$PY -B gt_run_history.py > gt_run_history.log 2>&1; R=$?
say "   exit $R ; $(grep '^tests' gt_run_history.log | cut -c1-600)"
grep '^pass ' gt_run_history.log | cut -c1-900 >> $LOG
say "queue 6 finished"
