#!/bin/bash
cd ~/t4c_work
W=/mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch
{
echo "=== TEST C (J/psi only, 3000 ev) ==="
timeout 900 ./t4c_probe 3000 20261501 443 $W/k1_set_C.txt $W/k1_C.csv 2>&1 | grep -v "^ |" | grep -v "^ \*"
echo "exitC=$?"
echo
echo "=== TEST D (Ups1S only, 3000 ev) ==="
timeout 900 ./t4c_probe 3000 20261501 553 $W/k1_set_D.txt $W/k1_D.csv 2>&1 | grep -v "^ |" | grep -v "^ \*"
echo "exitD=$?"
} > $W/k1_probe_CD.txt 2>&1
echo done
