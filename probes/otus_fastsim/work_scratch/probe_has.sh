#!/bin/bash
cd ~/t4c_work
P=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot
T=/tmp/t4c_has_test
./t4c_onia_bias_gen 10000 20261601 $T.csv test100443 100443 $P/set_100443_unbiased.txt 0 2>/dev/null | grep "^BATCH"
./t4c_k1_statecheck2 10000 20261601 100443 $P/set_100443_unbiased.txt 0 2>/dev/null | grep -E "^(CHECK|DIRECT)"
rm -f $T.csv
