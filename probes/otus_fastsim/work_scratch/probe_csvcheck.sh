#!/bin/bash
W=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot
cd $W
for f in gen_*.csv; do
  n=$(wc -l < "$f")
  h=$(grep -c "^source," "$f")
  bad=$(awk -F, 'NF!=16' "$f" | wc -l)
  echo "$f lines=$n headers=$h badcols=$bad"
done
