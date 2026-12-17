#!/bin/bash
W=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot
ls -l --time-style=full-iso $W/status.txt $W/timings.txt
echo "== procs:"
ps -eo pid,ppid,etime,args | grep "[t]4c_onia_bias_gen" | sed 's/ \(.*\)\(gen_\|set_\)/ \1\2/' | head -20
echo "== count:"; ps -eo args | grep -c "[t]4c_onia_bias_gen"
