#!/bin/bash
# Fifth GPU queue of 2026-12-09 (probe): world Q3 of the charge-row probe with steeper efficiency slopes
# (qc_run_slope.py; predictions PS1 to PS5 are in its docstring, written before any run).
#   0  wait for queue 4 to finish
#   1  smoke (amplitude 0.07, small pools, one noisy copy): must exit 0 and write its json
#   2  full size, amplitude 0.07 (slope 1.4 GeV)
#   3  full size, amplitude 0.0315 (slope 0.63 GeV)
cd /c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-09_charge_rows_in_the_chain || exit 1
PY=../../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=gpu_queue_5.log
Q4=../2026-12-09_global_track_rule/gpu_queue_4.log
say() { echo "$(date +%H:%M:%S) $*" >> $LOG; }
wait_gpu() { n=0; while [ $n -lt 2 ]; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' \r'); if [ "$u" -lt 3000 ]; then n=$((n+1)); else n=0; fi; sleep 20; done; }
say "queue 5 started; waits for queue 4"
until grep -q "queue 4 finished" $Q4 2>/dev/null; do sleep 30; done
wait_gpu
say "1 smoke, amplitude 0.07"
rm -rf slope_0.07
NC_SMOKE=1 QC_EFF=0.07 $PY -B qc_run_slope.py > qc_run_slope_0.07_smoke.log 2>&1; R=$?
say "   exit $R ; $(grep '^slope' qc_run_slope_0.07_smoke.log | cut -c1-300)"
if [ $R -ne 0 ] || [ ! -f slope_0.07/qc_run_slope_smoke.json ]; then say "   smoke failed: stopping"; say "queue 5 finished"; exit 1; fi
for A in 0.07 0.0315; do
  wait_gpu
  say "full size, amplitude $A"
  QC_EFF=$A $PY -B qc_run_slope.py > qc_run_slope_$A.log 2>&1; R=$?
  say "   exit $R ; $(grep '^slope' qc_run_slope_$A.log | cut -c1-300)"
  say "   $(grep '^tests' qc_run_slope_$A.log | tail -1 | cut -c1-500)"
done
say "queue 5 finished"
