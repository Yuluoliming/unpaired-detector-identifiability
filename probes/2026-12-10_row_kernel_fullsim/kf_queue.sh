#!/bin/bash
# GPU part of the row "kernel against the full simulation", part B (probe).  Run through the lock:
#   bash /d/otus_program_data/probe_cache/locks/gpu_lock.sh bash kf_queue.sh
#   1  smoke (one shard, two kernel worlds): extract -> rows K -> run ; stop unless KB2, KB3, KB4 pass
#   2  full (held-out splits, 16 kernel worlds): extract -> rows K -> run
HERE=/c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-10_row_kernel_fullsim
cd $HERE || exit 1
PY=../../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=kf_queue.log
say() { echo "$(date +%H:%M:%S) $*" >> $LOG; }
flag() { $PY -B -c "import json, sys; j = json.load(open(sys.argv[1], encoding='utf-8')); t = j.get('tests', j); print(int(bool(t[sys.argv[2]]['pass'])))" "$@" 2>/dev/null | tr -d '\r'; }
say "queue started ; GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
for MODE in smoke full; do
  if [ $MODE = smoke ]; then export KF_SMOKE=1; T=_vt_smoke; else export KF_SMOKE=0; T=_vt; fi
  $PY -B kf_extract.py > kf_extract$T.log 2>&1; R=$?; say "$MODE extract: exit $R ; $(grep '^KB2' kf_extract$T.log | cut -c1-200)"
  if [ $R -ne 0 ] || [ "$(flag kf_extract$T.json KB2)" != "1" ]; then say "   stopping: the extraction failed or KB2 did not pass"; say "queue finished"; exit 1; fi
  $PY -B kf_rows.py K > kf_rows_K$T.log 2>&1; R=$?; say "$MODE rows: exit $R ; $(grep '^KB4' kf_rows_K$T.log | cut -c1-260)"
  if [ $R -ne 0 ] || [ "$(flag kf_rows$T.json KB4)" != "1" ]; then say "   stopping: the rows failed or KB4 did not pass"; say "queue finished"; exit 1; fi
  $PY -B kf_run.py > kf_run$T.log 2>&1; R=$?; say "$MODE run: exit $R ; $(grep '^KB3' kf_run$T.log | cut -c1-200)"
  if [ $R -ne 0 ] || [ "$(flag kf_run$T.json KB3)" != "1" ]; then say "   stopping: the run failed or KB3 did not pass"; say "queue finished"; exit 1; fi
done
say "GPU part finished"
