#!/bin/bash
# T4c K4: run one production batch and record its wall clock.
# usage: t4c_k4_run_one.sh <tag> <seed> <n_events> <state> <subset>
set -u
TAG=$1; SEED=$2; NEV=$3; ST=$4; SUB=$5
OUT=/mnt/d/otus_program_data/otus_fastsim/priors/biased_v1
SET=$OUT/settings/set_${ST}_${SUB}.txt
QED=0; [ "$SUB" = "fsr" ] && QED=1
CSV=$OUT/raw/${ST}_${SUB}/${TAG}.csv
T0=$(date +%s.%N)
~/t4c_work/t4c_onia_bias_gen "$NEV" "$SEED" "$CSV" "$TAG" "$ST" "$SET" "$QED"
RC=$?
T1=$(date +%s.%N)
echo "$TAG $SEED $NEV $ST $SUB $T0 $T1" >> $OUT/timings.txt
echo "DONE $TAG rc=$RC wall=$(echo "$T1 - $T0" | bc)" >> $OUT/logs/${TAG}.log
