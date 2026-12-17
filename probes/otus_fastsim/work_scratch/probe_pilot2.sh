#!/bin/bash
cd /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot
for f in gen_*.csv; do
  n=$(($(wc -l < "$f")-1))
  printf "%-28s %6d\n" "$f" "$n"
done
echo "running: $(pgrep -fc '[t]4c_onia_bias_gen')"
date -u +%H:%M
