#!/bin/bash
cd ~/t4c_work
W=/mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch
{
echo "=== TEST G (charmonium->443 only, bottomonium default, bias) ==="
timeout 900 ./t4c_probe 2000 20261501 443 $W/k1_set_G.txt $W/k1_G.csv 2>&1 | grep -v "^ |" | grep -v "^ \*"
echo
echo "=== TEST H (bottomonium emptied, charmonium default, bias) ==="
timeout 900 ./t4c_probe 2000 20261501 443 $W/k1_set_H.txt $W/k1_H.csv 2>&1 | grep -v "^ |" | grep -v "^ \*"
} > $W/k1_probe_GH.txt 2>&1
echo done
