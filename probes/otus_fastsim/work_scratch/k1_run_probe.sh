#!/bin/bash
cd ~/t4c_work
W=/mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch
rm -f $W/k1_A.csv $W/k1_B.csv
{
echo "=== TEST A (baseline, no bias) ==="
timeout 600 ./t4c_probe 5000 20261501 443 $W/k1_set_A.txt $W/k1_A.csv 2>&1
echo "exitA=$?"
echo
echo "=== TEST B (bias2Selection on) ==="
timeout 600 ./t4c_probe 5000 20261501 443 $W/k1_set_B.txt $W/k1_B.csv 2>&1
echo "exitB=$?"
} > $W/k1_probe_out.txt 2>&1
echo done
