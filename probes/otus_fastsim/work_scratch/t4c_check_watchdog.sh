#!/bin/bash
B=/mnt/d/otus_program_data/otus_fastsim/priors/biased_v1
echo "=== watchdog procs: $(pgrep -fc '[t]4c_k4_watchdog')"
echo "=== chain procs: $(pgrep -fc '[t]4c_k4_chain')"
echo "=== gen procs: $(pgrep -fc '[t]4c_onia_bias_gen')"
echo "=== deadline.txt: $(cat $B/deadline.txt)"
echo "=== launch_utc: $(cat $B/launch_utc.txt)"
echo "=== now epoch: $(date +%s) utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "=== watchdog script"; cat /mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/t4c_k4_watchdog.sh
