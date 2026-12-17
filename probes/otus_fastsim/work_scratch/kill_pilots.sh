#!/bin/bash
pkill -f "[t]4c_onia_bias_gen"
sleep 3
echo "remaining: $(pgrep -fc '[t]4c_onia_bias_gen')"
echo "FINISHED_AT $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot/status.txt
