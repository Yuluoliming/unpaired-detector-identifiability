#!/bin/bash
cd ~/t4c_work
W=/mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch
{
echo "=== TEST I: J/psi only (doubles fixed), 3000 ev, no bias ==="
timeout 900 ./t4c_probe 3000 20261501 443 /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot/set_443_unbiased.txt $W/k1_I.csv 2>&1 | grep -E "SUMMARY|WEIGHTS|SIGMA|IDS|FAILED|REJECTED"
echo "=== TEST J: Ups1S only (doubles fixed), 3000 ev, no bias ==="
timeout 900 ./t4c_probe 3000 20261701 553 /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot/set_553_unbiased.txt $W/k1_J.csv 2>&1 | grep -E "SUMMARY|WEIGHTS|SIGMA|IDS|FAILED|REJECTED"
} > $W/k1_probe_IJ.txt 2>&1
echo done
