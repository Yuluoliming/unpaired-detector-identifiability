#!/bin/bash
cd /mnt/c/Users/AhrixMarin/Desktop/otus_program || exit 1
echo "=== plan lines:"; wc -l < /mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/t4c_k4_plan.txt
echo "=== batches done per state/subset:"
for d in /mnt/d/otus_program_data/otus_fastsim/priors/biased_v1/raw/*/; do
  n=$(grep -l "BATCH" "$d"logs/*.log 2>/dev/null | wc -l)
  t=$(ls "$d"logs/*.log 2>/dev/null | wc -l)
  echo "$d done=$n started=$t"
done
echo "=== running gen:"; pgrep -fc "[t]4c_onia_bias_gen" || echo 0
echo "=== running k4 scripts:"; pgrep -fc "t4c_k4_run" || echo 0
echo "=== now:"; date -u +%FT%TZ
echo "=== launch:"; cat /mnt/d/otus_program_data/otus_fastsim/priors/biased_v1/launch_utc.txt 2>/dev/null
echo "=== deadline:"; cat /mnt/d/otus_program_data/otus_fastsim/priors/biased_v1/deadline.txt 2>/dev/null
