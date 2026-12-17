#!/bin/bash
# Probe (sandbox seeds 73971001..): the earlier Z generator (scripts/otus_fastsim/code/t8a_fsr_v2_gen.cc, source unchanged)
# at 8 TeV with multiparton interactions and hadronisation switched off.  Runs inside WSL.
# usage: wsl.exe bash <this file> <folder for the csv files, /mnt/... path> <events per job> <jobs>
W=/mnt/c/Users/AhrixMarin/Desktop/otus_program
P=$W/probes/2026-11-28_z_truth_sample
OUT="$1"; N="$2"; NJOB="$3"
mkdir -p ~/ztruth "$OUT" && cd ~/ztruth
g++ -O2 -std=c++17 -o zgen $W/scripts/otus_fastsim/code/t8a_fsr_v2_gen.cc -I$HOME/hep/pythia8/include -L$HOME/hep/pythia8/lib -lpythia8 -Wl,-rpath,$HOME/hep/pythia8/lib || exit 2
START=$(date +%s)
for j in $(seq 1 "$NJOB"); do
  s=$((73971000 + j))
  ( /usr/bin/time -f "TIME seed=$s wall=%e" ./zgen $N $s zfast_$s.csv z 23 $P/z_8tev_fast.txt 1 > zfast_$s.log 2>&1 ) &
done
wait
echo "all jobs: wall $(( $(date +%s) - START )) s for $NJOB x $N events"
grep -h "TIME\|BATCH" zfast_*.log | cut -c1-170 | head -6
cp zfast_*.csv "$OUT"/
