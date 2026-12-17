#!/bin/bash
cd ~/t4c_work
P=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot
./t4c_mothers 2 20261701 553 $P/set_553_unbiased.txt 2>/dev/null | grep -E "EVENT|id="
echo ===
./t4c_mothers 3 20261501 443 $P/set_443_unbiased.txt 2>/dev/null | grep -E "EVENT|id="
