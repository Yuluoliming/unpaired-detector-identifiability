#!/bin/bash
# Upsilon(2S) and Upsilon(3S) model samples: the Upsilon(1S) gun with the inserted onium changed to 100553 and
# 200553.  Same recipe, same seeds' scheme, same cuts (soft muon 3.5 GeV, |eta| < 2.4, pT 9-150 and 20-150).
set -u
ROOT=/mnt/c/Users/AhrixMarin/Desktop/otus_program
PROBE=$ROOT/probes/2026-11-29_upsilon_gen
W=$HOME/ups_work
mkdir -p "$W" "$PROBE/logs"

build() {   # name
  cp "$PROBE/upsilon_gun_$1.cc" "$W/"
  ( cd "$W" && g++ -O2 -std=c++17 -o "upsilon_gun_$1" "upsilon_gun_$1.cc" -I$HOME/hep/pythia8/include -L$HOME/hep/pythia8/lib -lpythia8 -Wl,-rpath,$HOME/hep/pythia8/lib ) || exit 2
}

jobs_run() {   # name tag firstseed njobs events ptMin ptPow datadir
  local START=$(date +%s)
  seq 1 "$4" | xargs -P 32 -I{} bash -c "$W/upsilon_gun_$1 $5 \$(($3 + {})) $8/$2_\$(($3 + {})).bin $2_\$(($3 + {})) $6 150 2.7 1 $7 3.5 2.4 > $PROBE/logs/$2_\$(($3 + {})).log 2>&1"
  echo "$2: wall $(( $(date +%s) - START )) s for $4 x $5 events"
  echo "$2 BATCH lines: $(grep -h '^BATCH' $PROBE/logs/$2_*.log | wc -l)"
}

build 2s
build 3s
mkdir -p /mnt/d/otus_program_data/UPS2S /mnt/d/otus_program_data/UPS3S
jobs_run 2s lo 75200000 50 1000000 9 4 /mnt/d/otus_program_data/UPS2S
jobs_run 2s hi 75210000 200 1000000 20 4 /mnt/d/otus_program_data/UPS2S
jobs_run 3s lo 75300000 50 1000000 9 4 /mnt/d/otus_program_data/UPS3S
jobs_run 3s hi 75310000 200 1000000 20 4 /mnt/d/otus_program_data/UPS3S
du -sh /mnt/d/otus_program_data/UPS2S /mnt/d/otus_program_data/UPS3S
