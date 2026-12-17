#!/bin/bash
cd ~/t4b_work
OUT=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4b_g1
mkdir -p $OUT
date -u +"START %Y-%m-%dT%H:%M:%SZ"
./t4b_onia_fsr_gen 20000 20261201 $OUT/jpsi_qedoff.csv g1off 443 0 > $OUT/log_off.txt 2>&1 &
P1=$!
./t4b_onia_fsr_gen 20000 20261201 $OUT/jpsi_qedon.csv  g1on  443 1 > $OUT/log_on.txt 2>&1 &
P2=$!
wait $P1 $P2
date -u +"END %Y-%m-%dT%H:%M:%SZ"
cat $OUT/log_off.txt
cat $OUT/log_on.txt
wc -l $OUT/jpsi_qedoff.csv $OUT/jpsi_qedon.csv
