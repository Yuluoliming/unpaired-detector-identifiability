#!/bin/bash
# Upsilon(1S) model sample: same particle-gun recipe as PSI2S/JPG2 (PYTHIA only decays the inserted onium).
# usage: wsl.exe bash run_ups.sh [smoke|formal]
set -u
ROOT=/mnt/c/Users/AhrixMarin/Desktop/otus_program
PROBE=$ROOT/probes/2026-11-29_upsilon_gen
DATA=/mnt/d/otus_program_data/UPS1S
W=$HOME/ups_work
STEP="${1:-formal}"
mkdir -p "$W" "$PROBE/logs" "$DATA"
cp "$ROOT/probes/2026-11-29_upsilon_gun/upsilon_gun.cc" "$W/"
cd "$W"
g++ -O2 -std=c++17 -o upsilon_gun upsilon_gun.cc -I$HOME/hep/pythia8/include -L$HOME/hep/pythia8/lib -lpythia8 -Wl,-rpath,$HOME/hep/pythia8/lib || exit 2

jobs_run() {   # tag firstseed njobs events ptMin ptPow
  local START=$(date +%s)
  seq 1 "$3" | xargs -P 32 -I{} bash -c "./upsilon_gun $4 \$(($2 + {})) $DATA/$1_\$(($2 + {})).bin $1_\$(($2 + {})) $5 150 2.7 1 $6 3.5 2.4 > $PROBE/logs/$1_\$(($2 + {})).log 2>&1"
  echo "$1: wall $(( $(date +%s) - START )) s for $3 x $4 events"
  echo "$1 BATCH lines: $(grep -h '^BATCH' $PROBE/logs/$1_*.log | wc -l)"
}

case "$STEP" in
  smoke)
    jobs_run smoke 73760100 1 1000000 20 4
    grep -h "^BATCH" $PROBE/logs/smoke_*.log
    ;;
  formal)
    jobs_run lo 75100000 50 1000000 9 4
    jobs_run hi 75110000 200 1000000 20 4
    ls "$DATA" | wc -l
    du -sh "$DATA"
    ;;
  *) echo "unknown step $STEP"; exit 1 ;;
esac
