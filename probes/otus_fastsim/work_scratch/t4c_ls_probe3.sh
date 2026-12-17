#!/bin/bash
B=/mnt/d/otus_program_data/otus_fastsim/priors/biased_v1
for f in $(ls -1 $B/raw/443_nofsr/logs/*.log | head -3); do echo "== $f"; grep -c BATCH "$f"; grep -m1 BATCH "$f"; done
echo "=== n logs"; ls -1 $B/raw/*/logs/*.log | wc -l
echo "=== grep BATCH count all"; grep -l BATCH $B/raw/*/logs/*.log 2>/dev/null | wc -l
