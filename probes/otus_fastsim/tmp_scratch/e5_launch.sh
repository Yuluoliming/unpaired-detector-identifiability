#!/bin/bash
cd /home/ahrixmarin/t4_work
rm -f batch_*.csv log_*.txt
NB=16
NEV=2200000
date -u +"%Y-%m-%dT%H:%M:%SZ" > launch_utc.txt
for i in $(seq 0 $((NB-1))); do
  SEED=$((20261106 + i))
  setsid nohup ./t4_e5_ups1s_gen $NEV $SEED /home/ahrixmarin/t4_work/batch_$i.csv b$i > /home/ahrixmarin/t4_work/log_$i.txt 2>&1 &
done
sleep 3
echo "=== launched ==="
ps -eo pid,etime,cmd | grep t4_e5_ups1s_gen | grep -v grep | head -20
echo "=== count ==="
ps -eo pid,cmd | grep -c "[t]4_e5_ups1s_gen"
