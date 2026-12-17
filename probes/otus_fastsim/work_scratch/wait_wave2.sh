#!/bin/bash
cd /mnt/d/otus_program_data/otus_fastsim/priors/fsr_v1
while [ "$(pgrep -fc "[t]4b_onia_fsr_gen")" -gt 0 ]; do sleep 120; done
echo "ALL_BATCHES_EXITED"
date -u
echo "--- batch log tails ---"
for f in logs/ups1s_*.txt; do tail -1 "$f"; done | sort | uniq -c | head
echo "--- csv rows ---"
wc -l raw/ups1s/*.csv | tail -1
echo "--- timings ups1s ---"
grep -c ups1s timings.txt
