#!/bin/bash
# Probe: timing and yield of gen/jpsi_gen_v2.cc (memo in the ancestor search) under trial settings.  Not a formal run.
# usage: run_trial.sh <events per job> <jobs per setting> <first seed> <setting> [<setting> ...]
W=/mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/2026-11-24_jpsi_sample
N=$1; J=$2; SEED=$3; shift 3
mkdir -p ~/jpsi2_work/trial && cd ~/jpsi2_work/trial
k=0
for t in "$@"; do
  for j in $(seq 1 $J); do
    s=$((SEED + k)); k=$((k + 1))
    ( /usr/bin/time -f "TIME $t seed=$s events=$N wall=%e user=%U" ../gen_v2 $N $s ${t}_$s.csv $t 443 $W/settings/$t.txt 1 > ${t}_$s.log 2>&1 ) &
  done
done
wait
cat *.log | grep -E "^BATCH|^TIME|REJECT|FAIL" > $W/trial/trial_N${N}_seed${SEED}.txt
cp *.csv $W/trial/
echo done
