#!/bin/bash
# Task PSI2S, payload.  psi(2S) particle gun (PYTHIA 8.318 decays an inserted psi(2S) to mu+ mu- with radiation).
# Runs inside WSL.  usage: wsl.exe bash run_psi2s.sh <step> ; steps: known_answer | smoke | formal
set -u
ROOT=/mnt/c/Users/AhrixMarin/Desktop/otus_program
PAY=$ROOT/task_book/PSI2S_payload
STUDY=$ROOT/studies/PSI2S
DATA=/mnt/d/otus_program_data/PSI2S
W=$HOME/psi2s_work
STEP="$1"
mkdir -p "$W" "$STUDY/logs" "$STUDY/work" "$DATA"
cp "$PAY/psi2s_gun.cc" "$W/"
cd "$W"
g++ -O2 -std=c++17 -o psi2s_gun psi2s_gun.cc -I$HOME/hep/pythia8/include -L$HOME/hep/pythia8/lib -lpythia8 -Wl,-rpath,$HOME/hep/pythia8/lib || exit 2

jobs_run() {   # tag, first seed, jobs, events per job, ptMin, ptPow, output folder ; pT up to 150, |y| < 2.7,
               # radiation on, muons pT > 3.5 and |eta| < 2.4 (the selection of the analysis)
  local START=$(date +%s)
  seq 1 "$3" | xargs -P 32 -I{} bash -c "./psi2s_gun $4 \$(($2 + {})) $7/$1_\$(($2 + {})).bin $1_\$(($2 + {})) $5 150 2.7 1 $6 3.5 2.4 > $STUDY/logs/$1_\$(($2 + {})).log 2>&1"
  echo "$1: wall $(( $(date +%s) - START )) s for $3 x $4 events"
  echo "$1 jobs with a BATCH line: $(cat $STUDY/logs/$1_*.log | grep -c '^BATCH')"
}

case "$STEP" in
  known_answer)
    # K1 and K2: the counts and the mass scale of the probe (probes/2026-11-29_psi2s_gun), same seed and settings
    ./psi2s_gun 20000 73760002 $STUDY/work/k1_73760002.bin k1 9 150 2.7 1 4 3.5 2.4 > $STUDY/logs/k1_73760002.log 2>&1
    grep -h "^BATCH" $STUDY/logs/k1_73760002.log
    ;;
  smoke)
    jobs_run smoke_lo 74790000 1 100000 9 4 $STUDY/work
    jobs_run smoke_hi 74790100 1 100000 20 4 $STUDY/work
    grep -h "^BATCH" $STUDY/logs/smoke_*.log
    ;;
  formal)
    jobs_run lo 74700000 50 1000000 9 4 $DATA
    jobs_run hi 74710000 200 1000000 20 4 $DATA
    ls $DATA | wc -l
    ;;
  *) echo "unknown step $STEP"; exit 1 ;;
esac
