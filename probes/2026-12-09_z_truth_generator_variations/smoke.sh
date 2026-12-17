#!/bin/bash
# KZ1 (1e6 events, seed 74100001, nominal settings) and a 1e5-event timing job of every variation, all at once (10 jobs)
R=/mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-09_z_truth_generator_variations
W=$HOME/ztv_work
C=/mnt/d/otus_program_data/probe_cache/z_truth_variations_2026-12-09
mkdir -p $C/smoke $R/logs
cd $W
t() { /usr/bin/time -f "$1 wall %e s" "${@:2}"; }
( T0=$(date +%s); nice -n 10 ./z_pythia_v3 1000000 74100001 $C/smoke/ka_74100001.bin ka_74100001 $R/settings/A0.txt 3.5 2.4 > $R/logs/ka_74100001.log 2>&1; echo "KA wall $(( $(date +%s)-T0 )) s" ) &
for g in F1 F2 F3 F4 F5 P1 P2 P3 M1; do
  ( T0=$(date +%s); nice -n 10 ./z_pythia_v3 100000 76999001 $C/smoke/sm_$g.bin sm_$g $R/settings/$g.txt 3.5 2.4 > $R/logs/smoke_$g.log 2>&1; echo "$g 1e5 events wall $(( $(date +%s)-T0 )) s, exit $?" ) &
done
wait
