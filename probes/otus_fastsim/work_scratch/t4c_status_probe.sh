#!/bin/bash
echo "=== K4 processes: $(pgrep -fc '[t]4c_onia_bias_gen')"
echo "=== elapsed since launch"
if [ -f /mnt/d/otus_program_data/otus_fastsim/priors/biased_v1/launch_epoch.txt ]; then
  L=$(cat /mnt/d/otus_program_data/otus_fastsim/priors/biased_v1/launch_epoch.txt); echo "launch=$L  now=$(date +%s)  elapsed_s=$(( $(date +%s) - L ))"
fi
echo "=== n csv / rows per dir"
for d in /mnt/d/otus_program_data/otus_fastsim/priors/biased_v1/raw/*/; do
  n=$(ls $d*.csv 2>/dev/null | wc -l)
  r=$(cat $d*.csv 2>/dev/null | wc -l)
  echo "$(basename $d) n_csv=$n lines=$r"
done
echo "=== timings count: $(wc -l < /mnt/d/otus_program_data/otus_fastsim/priors/biased_v1/timings.txt 2>/dev/null)"
echo "=== last 3 timings"
tail -3 /mnt/d/otus_program_data/otus_fastsim/priors/biased_v1/timings.txt 2>/dev/null
echo "=== chains_done: $(wc -l < /mnt/d/otus_program_data/otus_fastsim/priors/biased_v1/chains_done.txt 2>/dev/null)"
echo
echo "=== K1 statecheck procs: $(pgrep -fc '[t]4c_k1_statecheck2')"
for f in /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k1_statecheck/state_*.log; do
  echo "--- $f"
  tail -7 "$f"
done
