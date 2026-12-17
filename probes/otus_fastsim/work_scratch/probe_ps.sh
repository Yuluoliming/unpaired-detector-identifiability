#!/bin/bash
ps -eo pid,etimes,pcpu,rss,args --sort=-pcpu | grep "[t]4c_onia_bias_gen" | sed 's|/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot/||' | cut -c1-150
echo "--- load:"; cat /proc/loadavg
