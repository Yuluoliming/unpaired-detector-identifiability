#!/bin/bash
cd /home/ahrixmarin/t4_work || exit 1
for i in 16 17; do
  seed=$((20261106 + i))
  setsid nohup ./t4_e5_ups1s_gen 2200000 $seed /home/ahrixmarin/t4_work/batch_$i.csv b$i > log_$i.txt 2>&1 < /dev/null &
  sleep 2
done
sleep 3
echo "csv_files=$(ls batch_*.csv | wc -l)"
echo "procs=$(ps -ef | grep t4_e5_ups1s_gen | grep -v grep | wc -l)"
ps -ef | grep t4_e5_ups1s_gen | grep -v grep | tail -3
