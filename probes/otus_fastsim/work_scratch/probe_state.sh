#!/bin/bash
cd /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot
echo "timings:"; cat timings.txt; echo "running: $(pgrep -fc '[t]4c_onia_bias_gen')"
date -u +%H:%M:%S
