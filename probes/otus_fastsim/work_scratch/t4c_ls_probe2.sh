#!/bin/bash
B=/mnt/d/otus_program_data/otus_fastsim/priors/biased_v1
echo "=== logs dir"; ls -1 $B/raw/443_nofsr/logs/ | head -6
echo "=== log tail"; tail -4 $B/raw/443_nofsr/logs/$(ls -1 $B/raw/443_nofsr/logs/ | head -1)
echo "=== chain script"; cat /mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/t4c_k4_chain.sh
echo "=== drivers"; ls -1 $B
