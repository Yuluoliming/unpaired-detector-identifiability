#!/bin/bash
cd ~/t4b_work
OUT=/mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t4b_rate
mkdir -p $OUT
date -u +"START %Y-%m-%dT%H:%M:%SZ"
./t4b_onia_fsr_gen 20000 20261301 $OUT/psi2s_rate.csv rate_psi2s 100443 1 > $OUT/log_psi2s.txt 2>&1 &
P1=$!
./t4b_onia_fsr_gen 20000 20261401 $OUT/ups1s_rate.csv rate_ups1s 553 1 > $OUT/log_ups1s.txt 2>&1 &
P2=$!
wait $P1 $P2
date -u +"END %Y-%m-%dT%H:%M:%SZ"
grep BATCH $OUT/log_psi2s.txt $OUT/log_ups1s.txt
wc -l $OUT/psi2s_rate.csv $OUT/ups1s_rate.csv
