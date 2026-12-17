#!/bin/bash
cd ~/t4c_work
W=/mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch
{
echo "=== TEST E (J/psi only + bias pow4 ref4, 5000 ev) ==="
/usr/bin/time -f "WALL %e s" timeout 900 ./t4c_probe 5000 20261501 443 $W/k1_set_E.txt $W/k1_E.csv 2>&1 | grep -v "^ |" | grep -v "^ \*"
echo
echo "=== TEST F (Ups1S only + bias pow4 ref3, 5000 ev) ==="
/usr/bin/time -f "WALL %e s" timeout 900 ./t4c_probe 5000 20261501 553 $W/k1_set_F.txt $W/k1_F.csv 2>&1 | grep -v "^ |" | grep -v "^ \*"
} > $W/k1_probe_EF.txt 2>&1
echo done
