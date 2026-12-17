#!/bin/bash
cd /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot
for f in gen_*.csv; do printf "%-28s %6d\n" "$f" $(($(wc -l < "$f") - 1)); done
