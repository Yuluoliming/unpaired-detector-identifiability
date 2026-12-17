#!/bin/bash
# Seventh GPU queue of 2026-12-09 (probe): the dump of the kit for the second implementation of the template chain
# (dump_kit.py, written by a Sonnet sub-agent; run here by Fable).
#   0  wait for queue 6 to finish
#   1  smoke dump (first chunks of every line)
#   2  full dump (four lines); the script itself compares its reference with the stored gi_<line>_p1.npz
#   3  hashes of the inputs
# Known answer (written before the run): KD1  the reference histograms of N and Nnp made in the dump equal the stored
#   gi_<line>_p1.npz ones to 1e-9 of the largest bin for every line (sums on the GPU are not bit-reproducible).
cd /c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-09_tmrev_kit || exit 1
PY=../../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=gpu_queue_7.log
Q6=../2026-12-09_global_track_rule/gpu_queue_6.log
say() { echo "$(date +%H:%M:%S) $*" >> $LOG; }
wait_gpu() { n=0; while [ $n -lt 2 ]; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' \r'); if [ "$u" -lt 3000 ]; then n=$((n+1)); else n=0; fi; sleep 20; done; }
say "queue 7 started; waits for queue 6"
until grep -q "queue 6 finished" $Q6 2>/dev/null; do sleep 30; done
wait_gpu
say "1 smoke dump"
$PY -B dump_kit.py --smoke > dump_smoke.log 2>&1; R=$?
say "   exit $R ; $(tail -5 dump_smoke.log | tr '\n' '|' | cut -c1-500)"
if [ $R -ne 0 ]; then say "   smoke dump failed: stopping"; say "queue 7 finished"; exit 1; fi
wait_gpu
say "2 full dump"
$PY -B dump_kit.py > dump_full.log 2>&1; R=$?
say "   exit $R ; $(tail -6 dump_full.log | tr '\n' '|' | cut -c1-600)"
if [ $R -ne 0 ]; then say "   full dump failed: stopping"; say "queue 7 finished"; exit 1; fi
say "3 hashes"
$PY -B make_hashes.py > make_hashes.log 2>&1; say "   exit $? ; $(tail -3 make_hashes.log | tr '\n' '|' | cut -c1-300)"
say "queue 7 finished"
