#!/bin/bash
# Task ZTG1-r, payload.  Runs inside WSL (PYTHIA 8.318 in $HOME/hep/pythia8).
# usage: wsl.exe bash run_ztg1r.sh <step> ; steps: known_answer | smoke | formal
# Paths are fixed here on purpose: one task, one place.
set -u
ROOT=/mnt/c/Users/AhrixMarin/Desktop/otus_program
PAY=$ROOT/task_book/ZTG1r_payload
STUDY=$ROOT/studies/ZTG1-r
DATA=/mnt/d/otus_program_data/ZTG1-r
W=$HOME/ztg1r_work
STEP="$1"
mkdir -p "$W" "$STUDY/logs" "$STUDY/work" "$DATA"
cp "$PAY/z_pythia_v3.cc" "$PAY/z_8tev_fast.txt" "$W/"
cd "$W"
g++ -O2 -std=c++17 -o z_pythia_v3 z_pythia_v3.cc -I$HOME/hep/pythia8/include -L$HOME/hep/pythia8/lib -lpythia8 -Wl,-rpath,$HOME/hep/pythia8/lib || exit 2

jobs_run() {   # tag, first seed, jobs, events per job, output folder, muPtMin, muEtaMax
  local START=$(date +%s)
  seq 1 "$3" | xargs -P 32 -I{} bash -c "./z_pythia_v3 $4 \$(($2 + {})) $5/$1_\$(($2 + {})).bin $1_\$(($2 + {})) z_8tev_fast.txt $6 $7 > $STUDY/logs/$1_\$(($2 + {})).log 2>&1"
  echo "$1: wall $(( $(date +%s) - START )) s for $3 x $4 events"
  echo "$1 jobs with a BATCH line: $(cat $STUDY/logs/$1_*.log | grep -c '^BATCH')"
}

case "$STEP" in
  known_answer)
    # the first formal seed of ZTG1, into the work folder: must give ZTG1's part_74100001.bin back
    jobs_run ka 74100000 1 1000000 $STUDY/work 3.5 2.4
    grep -h "BATCH" $STUDY/logs/ka_74100001.log
    ;;
  smoke)
    jobs_run smoke 74090000 2 100000 $STUDY/work 3.5 2.4
    jobs_run smokefull 74390000 1 100000 $STUDY/work 0 1000
    grep -h "BATCH" $STUDY/logs/smoke_*.log $STUDY/logs/smokefull_*.log
    ;;
  formal)
    jobs_run part 74100000 73 1000000 $DATA 3.5 2.4
    jobs_run full 74400000 20 1000000 $DATA 0 1000
    ls $DATA | wc -l
    ;;
  *) echo "unknown step $STEP"; exit 1 ;;
esac
