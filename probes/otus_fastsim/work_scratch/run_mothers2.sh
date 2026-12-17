#!/bin/bash
cd ~/t4c_work
P=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot
./t4c_mothers 8 20261601 100443 $P/set_100443_unbiased.txt 2>/dev/null | grep -E "EVENT|id="
