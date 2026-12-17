#!/bin/bash
while [ "$(pgrep -fc "[t]4c_onia_bias_gen")" -gt 0 ]; do sleep 20; done
echo "PILOT_ALL_EXITED $(date -u +%Y-%m-%dT%H:%M:%SZ)"
cat /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot/timings.txt
