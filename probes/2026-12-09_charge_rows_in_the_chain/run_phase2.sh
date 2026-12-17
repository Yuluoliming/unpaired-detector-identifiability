#!/usr/bin/env bash
# Phase 2 of the charge-row probe: GPU.  Start only when nvidia-smi shows the GPU free (memory.used below 5000 MiB).
# Order: smoke on the GPU (known answers KQ0, KQ1, KQ2, KQ4) -> stop if one fails -> full size, worlds Q0 to Q4.
# Expected GPU time: smoke ~2 min, full ~25 to 35 min (budget 45).
cd "$(dirname "$0")" || exit 2
PY=../../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' \r')
echo "GPU memory in use: ${used} MiB"
[ "${used:-99999}" -gt 5000 ] && { echo "GPU busy: not starting"; exit 3; }
rm -f qc_run_smoke.json
NC_SMOKE=1 "$PY" -B qc_run.py --smoke --worlds Q0,Q1 --nrep 1 > qc_run_smoke.log 2>&1 || { echo "smoke crashed"; exit 4; }
grep -q '"KQ0".*"pass": true.*"KQ1".*"pass": true.*"KQ2".*"pass": true.*"KQ4".*"pass": true' qc_run_smoke.log || { echo "a known answer of the smoke failed: stopping"; exit 5; }
"$PY" -B qc_run.py > qc_run.log 2>&1
echo "full run exit $?"
"$PY" -B qc_plot.py
