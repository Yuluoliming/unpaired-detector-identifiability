#!/usr/bin/env bash
# Runs on the GPU, one job at a time, after the held-out choice of the correlation length has ended:
#   1. cl_neighbours.py  (the main configuration at the neighbouring correlation lengths; about 8 minutes)
#   2. vq_worlds.py      (validation worlds with the charge rows, sandbox, 8 copies per world; about 40 minutes)
#   3. cl_charge.py      (closed world: charge rows in the training do not change the choice of the length; about 30 minutes)
# usage: bash gpu_queue_after_cl.sh > gpu_queue_after_cl.log 2>&1
ROOT=/c/Users/AhrixMarin/Desktop/otus_program
PY=$ROOT/.venv/Scripts/python.exe
CL=$ROOT/probes/2026-12-10_correlation_length
VQ=$ROOT/probes/2026-12-10_validation_with_charge_rows
export PYTHONIOENCODING=utf-8
free_gpu() {   # the GPU is shared with other programs: wait until less than 3 GB is in use
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 3000 ]; do sleep 30; done
}

until grep -q "^done \|Traceback" "$CL/cl_select.log" 2>/dev/null; do sleep 20; done
date "+%H:%M:%S cl_select has ended"

free_gpu
cd "$CL" || exit 1
date "+%H:%M:%S start cl_neighbours ; GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
"$PY" -B cl_neighbours.py > cl_neighbours.log 2>&1
echo "exit $? cl_neighbours"
tail -2 cl_neighbours.log | cut -c1-300

free_gpu
cd "$VQ" || exit 1
date "+%H:%M:%S start vq_worlds ; GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
"$PY" -B vq_worlds.py > vq_worlds.log 2>&1
echo "exit $? vq_worlds"
tail -2 vq_worlds.log | cut -c1-300

free_gpu
cd "$CL" || exit 1
date "+%H:%M:%S start cl_charge ; GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
"$PY" -B cl_charge.py > cl_charge.log 2>&1
echo "exit $? cl_charge"
date "+%H:%M:%S queue after cl done"
tail -2 cl_charge.log | cut -c1-300
