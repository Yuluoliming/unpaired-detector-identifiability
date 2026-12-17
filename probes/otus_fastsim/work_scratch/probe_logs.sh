#!/bin/bash
W=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot
cd $W
echo "== BATCH lines:"; grep -h "^BATCH" *.log 2>/dev/null
echo "== non-banner log content (pow4_ref8 100443):"; grep -v -E "^ \*|^ \||^$" gen_100443_pow4_ref8.log | head -20
echo "== last lines unbiased 553:"; grep -v -E "^ \*|^ \||^$" gen_553_unbiased.log | tail -5
echo "== timings:"; cat timings.txt 2>/dev/null
echo "== cpu:"; ps -o pid,pcpu,etime,comm -C t4c_onia_bias 2>/dev/null | head -20
