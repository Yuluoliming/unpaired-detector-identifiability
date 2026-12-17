#!/bin/bash
W=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim
echo "== pilot timings:"; wc -l $W/t4c_k3_pilot/timings.txt 2>/dev/null
echo "== pilot csv lines:"; wc -l $W/t4c_k3_pilot/gen_*.csv 2>/dev/null | tail -20
echo "== procs bias_gen:"; pgrep -fc "[t]4c_onia_bias_gen"
echo "== procs statecheck:"; pgrep -fc "[t]4c_k1_statecheck"
echo "== k1 check lines:"; grep -h -E "^(CHECK|PRIMARY|LOWMASS|SIGMA|RUN|TWO_MU|OTHER)" /mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/k1_checks.txt 2>/dev/null
