#!/bin/bash
# usage: gen.sh <tag> <seed0> <njobs> <events per job> [outdir]
# runs jobs seed0+1..seed0+njobs, <=20 in parallel, nice 10; log per job in logs/
R=/mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-09_z_truth_generator_variations
W=$HOME/ztv_work
OUT=${5:-/mnt/d/otus_program_data/probe_cache/z_truth_variations_2026-12-09}
mkdir -p $OUT $R/logs
cd $W
T0=$(date +%s)
seq 1 $3 | xargs -P 20 -I{} bash -c "nice -n 10 $W/z_pythia_v3 $4 \$(($2 + {})) $OUT/$1_\$(($2 + {})).bin $1_\$(($2 + {})) $R/settings/$1.txt 3.5 2.4 > $R/logs/$1_\$(($2 + {})).log 2>&1"
echo "$1: wall $(( $(date +%s) - T0 )) s for $3 x $4 events"
echo "$1 jobs with a BATCH line: $(cat $R/logs/$1_*.log | grep -c '^BATCH')"
