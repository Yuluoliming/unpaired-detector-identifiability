#!/bin/bash
# Task JPG2, payload.  J/psi gun (PYTHIA 8.318 decays an inserted J/psi to mu+ mu- with radiation).  Runs inside WSL.
# usage: wsl.exe bash run_jpg2.sh <step> ; steps: known_answer | smoke | formal
set -u
ROOT=/mnt/c/Users/AhrixMarin/Desktop/otus_program
PAY=$ROOT/task_book/JPG2_payload
STUDY=$ROOT/studies/JPG2
DATA=/mnt/d/otus_program_data/JPG2
W=$HOME/jpg2_work
STEP="$1"
mkdir -p "$W" "$STUDY/logs" "$STUDY/work" "$DATA"
cp "$PAY/jpsi_gun_v2.cc" "$W/"
cd "$W"
g++ -O2 -std=c++17 -o jpsi_gun_v2 jpsi_gun_v2.cc -I$HOME/hep/pythia8/include -L$HOME/hep/pythia8/lib -lpythia8 -Wl,-rpath,$HOME/hep/pythia8/lib || exit 2

jobs_run() {   # tag, first seed, jobs, events per job, ptMin, ptPow, output folder ; pT up to 150 GeV, |y| < 2.7, radiation on, muons pT > 3.5, |eta| < 2.4
  local START=$(date +%s)
  seq 1 "$3" | xargs -P 32 -I{} bash -c "./jpsi_gun_v2 $4 \$(($2 + {})) $7/$1_\$(($2 + {})).bin $1_\$(($2 + {})) $5 150 2.7 1 $6 3.5 2.4 > $STUDY/logs/$1_\$(($2 + {})).log 2>&1"
  echo "$1: wall $(( $(date +%s) - START )) s for $3 x $4 events"
  echo "$1 jobs with a BATCH line: $(cat $STUDY/logs/$1_*.log | grep -c '^BATCH')"
}

case "$STEP" in
  known_answer)
    # K1: the count that jpsi_gun.cc and jpsi_gun_v2.cc gave in the probes for this seed (13625 pairs, 7915 photons)
    ./jpsi_gun_v2 20000 73760001 $STUDY/work/k1_73760001.bin k1 6 150 2.7 1 > $STUDY/logs/k1_73760001.log 2>&1
    grep -h "^BATCH" $STUDY/logs/k1_73760001.log
    # K2: a sample over the range of the first batch (pT from 6 GeV, uniform in log pT), to compare with it
    jobs_run k2 74180000 8 1000000 6 1 $STUDY/work
    ;;
  smoke)
    jobs_run smoke_lo 74190000 1 100000 9 4 $STUDY/work
    jobs_run smoke_hi 74190100 1 100000 20 4 $STUDY/work
    grep -h "^BATCH" $STUDY/logs/smoke_*.log
    ;;
  formal)
    jobs_run lo 74200000 50 1000000 9 4 $DATA
    jobs_run hi 74210000 200 1000000 20 4 $DATA
    ls $DATA | wc -l
    ;;
  *) echo "unknown step $STEP"; exit 1 ;;
esac
