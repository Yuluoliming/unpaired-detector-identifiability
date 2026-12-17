#!/usr/bin/env bash
# The GPU steps of gt_run.py, started only when the GPU is free (probe; 2026-12-09).
# Why: on 2026-12-09 from 00:11 another program (a game) held the GPU: 8.2 GB of 12.3 GB.  The field solve needs the
# GPU (the existing modules are written for CUDA and are not changed) and does not fit next to it.
# Order: wait until the game's process is gone -> stop if other programs still hold more than 5000 MiB ->
#        smoke with the reference's iteration cap (known answer KG2s) -> stop if it fails -> the full plan of gt_run.py.
cd "$(dirname "$0")" || exit 2
PY=../../.venv/Scripts/python.exe
LOG=run_when_gpu_free.log
echo "$(date '+%F %T') waiting for r5apex_dx12.exe to exit" > "$LOG"
while tasklist //FI "IMAGENAME eq r5apex_dx12.exe" 2>/dev/null | grep -qi r5apex; do sleep 60; done
sleep 20
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' \r')
echo "$(date '+%F %T') the game is gone; GPU memory held by other programs: ${used} MiB" >> "$LOG"
if [ "${used:-99999}" -gt 5000 ]; then echo "more than 5000 MiB still held: not starting" >> "$LOG"; exit 3; fi
NC_SMOKE=1 ND_ITERS=4 GT_RUNS=record PYTHONIOENCODING=utf-8 "$PY" -B gt_run.py > gt_run_smoke_iters4.log 2>&1 || { echo "smoke crashed" >> "$LOG"; exit 4; }
grep '^tests: ' gt_run_smoke_iters4.log >> "$LOG"
grep -q '^tests: .*"KG2s".*"pass": true' gt_run_smoke_iters4.log || { echo "KG2s did not pass: stopping before the full run" >> "$LOG"; exit 5; }
echo "$(date '+%F %T') KG2s passed; starting the full plan" >> "$LOG"
PYTHONIOENCODING=utf-8 "$PY" -B gt_run.py > gt_run.log 2>&1
echo "$(date '+%F %T') full run exit $?" >> "$LOG"
