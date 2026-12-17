#!/bin/bash
# all formal jobs of the nine variations and A0, one pool of 20 parallel jobs (nice 10), longest first
R=/mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-09_z_truth_generator_variations
W=$HOME/ztv_work
OUT=/mnt/d/otus_program_data/probe_cache/z_truth_variations_2026-12-09
mkdir -p $OUT $R/logs
LIST=$R/joblist.txt
: > $LIST
add() { tag=$1; seed0=$2; n=$3; for j in $(seq 1 $n); do echo "$tag $((seed0 + j))" >> $LIST; done; }
add F5 76250000 20
add M1 76290000 5
add P1 76260000 20
add P2 76270000 20
add P3 76280000 20
add A0 76200000 10
add F1 76210000 10
add F2 76220000 10
add F3 76230000 10
add F4 76240000 5
wc -l $LIST
cd $W
T0=$(date +%s)
cat $LIST | xargs -P 20 -L 1 bash -c 'nice -n 10 '$W'/z_pythia_v3 1000000 $1 '$OUT'/$0_$1.bin $0_$1 '$R'/settings/$0.txt 3.5 2.4 > '$R'/logs/$0_$1.log 2>&1'
echo "all done: wall $(( $(date +%s) - T0 )) s"
echo "jobs with a BATCH line: $(cat $R/logs/*_7[0-9]*.log | grep -c '^BATCH')"
