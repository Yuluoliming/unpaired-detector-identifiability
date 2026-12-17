#!/bin/bash
# Task ZTG1, payload.  Runs inside WSL (PYTHIA 8.318 in $HOME/hep/pythia8).
# usage: wsl.exe bash run_ztg1.sh <step> ; steps: known_answer | smoke | formal | validation
# Paths are fixed here on purpose: one task, one place.
set -u
ROOT=/mnt/c/Users/AhrixMarin/Desktop/otus_program
PAY=$ROOT/task_book/ZTG1_payload
STUDY=$ROOT/studies/ZTG1
DATA=/mnt/d/otus_program_data/ZTG1
W=$HOME/ztg1_work
STEP="$1"
mkdir -p "$W" "$STUDY/logs" "$STUDY/work" "$DATA"
cp "$PAY/z_pythia_v2.cc" "$PAY/z_8tev_fast.txt" "$PAY/z_8tev_default.txt" "$W/"
cd "$W"
PY="-I$HOME/hep/pythia8/include -L$HOME/hep/pythia8/lib -lpythia8 -Wl,-rpath,$HOME/hep/pythia8/lib"
g++ -O2 -std=c++17 -o z_pythia_v2 z_pythia_v2.cc $PY || exit 2

jobs_run() {   # tag, first seed, jobs, events per job, settings file, output folder
  local START=$(date +%s)
  seq 1 "$3" | xargs -P 32 -I{} bash -c "./z_pythia_v2 $4 \$(($2 + {})) $6/$1_\$(($2 + {})).bin $1_\$(($2 + {})) $5 > $STUDY/logs/$1_\$(($2 + {})).log 2>&1"
  echo "$1: wall $(( $(date +%s) - START )) s for $3 x $4 events"
  echo "$1 jobs with a BATCH line: $(cat $STUDY/logs/$1_*.log | grep -c '^BATCH')"
}

case "$STEP" in
  known_answer)
    # the earlier generator, same seed and settings, as the reference (its source is not changed)
    g++ -O2 -std=c++17 -o zgen_old $ROOT/scripts/otus_fastsim/code/t8a_fsr_v2_gen.cc $PY || exit 2
    ./zgen_old 250000 73971001 $STUDY/work/ka_old_73971001.csv z 23 z_8tev_fast.txt 1 > $STUDY/logs/ka_old_73971001.log 2>&1
    grep -h "BATCH" $STUDY/logs/ka_old_73971001.log | cut -c1-220
    jobs_run ka 73971000 1 250000 z_8tev_fast.txt $STUDY/work
    grep -h "BATCH" $STUDY/logs/ka_73971001.log
    ;;
  smoke)
    jobs_run smoke 74090000 2 100000 z_8tev_fast.txt $STUDY/work
    grep -h "BATCH" $STUDY/logs/smoke_*.log
    ;;
  formal)
    jobs_run part 74100000 73 1000000 z_8tev_fast.txt $DATA
    ls $DATA | wc -l
    ;;
  validation)
    # all PYTHIA defaults (multiparton interactions and hadronisation on), to compare with the fast settings
    jobs_run default 74110000 32 100000 z_8tev_default.txt $STUDY/work
    ;;
  *) echo "unknown step $STEP"; exit 1 ;;
esac
