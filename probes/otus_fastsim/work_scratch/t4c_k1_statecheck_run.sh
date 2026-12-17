#!/bin/bash
# T4c K1 state-restriction re-check with the FINAL production settings (bias on, FSR on).
OUT=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k1_statecheck; mkdir -p $OUT
BIN=$HOME/t4c_work/t4c_k1_statecheck2
[ -x $BIN ] || BIN=$HOME/t4c_work/t4c_k1_statecheck
BIN=$HOME/t4c_work/t4c_k1_statecheck2
S=/mnt/d/otus_program_data/otus_fastsim/priors/biased_v1/settings
for spec in "443 20261501 set_443_pow2_ref6" "100443 20261601 set_100443_pow2_ref6" "553 20261701 set_553_pow2_ref4"; do
  set -- $spec
  setsid nohup $BIN 10000 $2 $1 $S/$3.txt 1 > $OUT/state_$1.log 2>&1 &
  sleep 0.5
done
sleep 3
echo "launched $(pgrep -fc '[t]4c_k1_statecheck2')"
date -u +%Y-%m-%dT%H:%M:%SZ > $OUT/launch_utc.txt