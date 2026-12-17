#!/bin/bash
cd ~/t4c_work
W=/mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch
echo "=== I1: new restriction WITHOUT forced double mvec ==="
timeout 900 ./t4c_probe 3000 20261501 443 $W/k1_set_I1.txt $W/k1_I1.csv 2>&1 | grep -vE "^ \||^ \*" | grep -vE "^$"
