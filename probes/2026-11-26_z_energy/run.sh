#!/bin/bash
# Probe: the earlier Z generator (source unchanged) at Pythia's default 14 TeV and at 8 TeV, same settings otherwise.
W=/mnt/c/Users/AhrixMarin/Desktop/otus_program
P=$W/probes/2026-11-26_z_energy
mkdir -p ~/zenergy && cd ~/zenergy
g++ -O2 -std=c++17 -o zgen $W/scripts/otus_fastsim/code/t8a_fsr_v2_gen.cc -I$HOME/hep/pythia8/include -L$HOME/hep/pythia8/lib -lpythia8 -Wl,-rpath,$HOME/hep/pythia8/lib || exit 2
N=$1
for e in 14 8; do for j in 1 2; do
  s=$((73960000 + e * 10 + j))
  ( /usr/bin/time -f "TIME e=$e seed=$s wall=%e" ./zgen $N $s z_${e}tev_$s.csv z 23 $P/z_${e}tev.txt 1 > z_${e}tev_$s.log 2>&1 ) &
done; done
wait
grep -h "TIME\|REJECT\|BATCH" *.log | cut -c1-200
cp z_*tev_*.csv $P/
