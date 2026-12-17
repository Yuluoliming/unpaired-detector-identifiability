#!/bin/bash
cd ~/t4c_work
P=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot
OUT=/mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/k1_checks.txt
: > $OUT
run() { echo "--- $*" >> $OUT; "$@" >> $OUT 2>&1; }
(
  run ./t4c_k1_statecheck 10000 20261501 443 $P/set_443_unbiased.txt 1
  run ./t4c_k1_statecheck 10000 20261601 100443 $P/set_100443_unbiased.txt 1
  run ./t4c_k1_statecheck 10000 20261701 553 $P/set_553_unbiased.txt 1
  run ./t4c_k1_statecheck 20000 20261501 443 $P/set_443_unbiased.txt 1
  run ./t4c_k1_statecheck 20000 20261501 443 $P/set_443_unbiased.txt 0
) &
wait
echo CHECKS_DONE >> $OUT
