#!/bin/bash
cd ~/t4c_work
P=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot
echo "start $(date +%s.%N)"
/usr/bin/time -f "wall=%e cpu=%U" ./t4c_onia_bias_gen 3000 20261501 /tmp/speed.csv spd 443 $P/set_443_unbiased.txt 1 2>&1 | grep -E "^BATCH|^wall"
rm -f /tmp/speed.csv
