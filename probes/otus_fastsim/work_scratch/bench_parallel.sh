#!/bin/bash
cd ~/t4c_work
P=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot
for np in 8 16; do
  echo "== parallel $np x 2000 events"
  s=$(date +%s.%N)
  for i in $(seq 1 $np); do
    ./t4c_onia_bias_gen 2000 20261501 /tmp/bench_$i.csv b$i 443 $P/set_443_unbiased.txt 1 >/dev/null 2>&1 &
  done
  wait
  e=$(date +%s.%N)
  echo "np=$np wall=$(echo "$e - $s" | bc)"
  rm -f /tmp/bench_*.csv
done
echo "== cgroup cpu.max:"; cat /sys/fs/cgroup/cpu.max 2>/dev/null; cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null
echo "== lscpu:"; lscpu | grep -E "^CPU\(s\)|^Thread|^Core|^Socket|^Model name"
