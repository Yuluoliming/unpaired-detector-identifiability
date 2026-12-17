#!/bin/bash
B=/mnt/d/otus_program_data/otus_fastsim/priors/biased_v1
echo "=== settings"; ls -1 $B/settings/
echo "=== plan.txt"; head -6 $B/plan.txt
echo "=== raw 443_nofsr"; ls -1 $B/raw/443_nofsr/
echo "=== logs"; ls -1 $B/logs/ | head -8
echo "=== one log tail"; tail -3 $B/logs/$(ls -1 $B/logs/ | head -1)
echo "=== one csv head"; head -2 $B/raw/443_nofsr/$(ls -1 $B/raw/443_nofsr/ | head -1)
echo "=== timings all"; cat $B/timings.txt
