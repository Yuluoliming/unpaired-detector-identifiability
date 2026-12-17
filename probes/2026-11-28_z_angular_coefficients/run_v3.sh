#!/bin/bash
# Probe: 16 jobs x 1,000,000 Z events in the full phase space (no muon cuts), fast settings of ZTG1, with the
# muons before radiation written too.  Runs inside WSL.  Seeds 74300001 to 74300016 (not used anywhere else).
# usage: wsl.exe bash run_v3.sh
set -u
HERE=/mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/2026-11-28_z_angular_coefficients
DATA=/mnt/d/otus_program_data/probe_z_angular_2026-11-28
W=$HOME/z_angular_work
mkdir -p "$W" "$DATA" "$HERE/logs"
cp "$HERE/z_pythia_v3.cc" "$HERE/z_8tev_fast.txt" "$W/"
cd "$W"
g++ -O2 -std=c++17 -o z_pythia_v3 z_pythia_v3.cc -I$HOME/hep/pythia8/include -L$HOME/hep/pythia8/lib -lpythia8 -Wl,-rpath,$HOME/hep/pythia8/lib || exit 2
START=$(date +%s)
seq 1 16 | xargs -P 16 -I{} bash -c "./z_pythia_v3 1000000 \$((74300000 + {})) $DATA/full_\$((74300000 + {})).bin full_\$((74300000 + {})) z_8tev_fast.txt 0 1000 > $HERE/logs/full_\$((74300000 + {})).log 2>&1"
echo "wall $(( $(date +%s) - START )) s ; jobs with a BATCH line: $(cat $HERE/logs/full_*.log | grep -c '^BATCH')"
grep -h "^BATCH" $HERE/logs/full_74300001.log
ls -l $DATA | head -4
