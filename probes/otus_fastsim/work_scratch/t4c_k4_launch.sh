#!/bin/bash
# T4c K4: launch every batch listed in work/t4c_k4_plan.txt.
# Plan line format: <tag> <seed> <n_events> <state> <subset>
set -u
OUT=/mnt/d/otus_program_data/otus_fastsim/priors/biased_v1
mkdir -p $OUT/raw/jpsi_nofsr $OUT/raw/jpsi_fsr $OUT/raw/psi2s_nofsr $OUT/raw/psi2s_fsr \
         $OUT/raw/ups1s_nofsr $OUT/raw/ups1s_fsr $OUT/logs $OUT/settings
: > $OUT/timings.txt
echo "LAUNCH $(date -u +%Y-%m-%dT%H:%M:%SZ)" > $OUT/launch_utc.txt
N=0
while read -r TAG SEED NEV ST SUB; do
  [ -z "${TAG:-}" ] && continue
  setsid nohup bash /mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/t4c_k4_run_one.sh "$TAG" "$SEED" "$NEV" "$ST" "$SUB" \
      > $OUT/logs/${TAG}.log 2>&1 &
  N=$((N+1))
done < /mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/t4c_k4_plan.txt
echo "LAUNCHED $N batches"
