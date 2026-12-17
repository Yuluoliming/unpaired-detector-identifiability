#!/bin/bash
cd ~/t4c_work
P=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot
/usr/bin/time -f "unbiased20k wall=%e cpu=%U" ./t4c_onia_bias_gen 20000 20261501 /tmp/b20k.csv u20 443 $P/set_443_unbiased.txt 0 2>&1 | tail -2
rm -f /tmp/b20k.csv
