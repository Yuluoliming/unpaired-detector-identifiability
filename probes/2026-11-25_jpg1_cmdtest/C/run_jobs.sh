#!/bin/bash
# JPG1: run J jobs of the generator side by side and wait for all of them.
# usage: run_jobs.sh <binary> <settings file> <output folder> <tag> <events per job> <first seed> <jobs>
# Job j (0 .. J-1) uses seed <first seed> + j and writes <tag>_<seed>.csv and <tag>_<seed>.log.
# Prints the BATCH and TIME lines of every job, and any line that reports a rejected setting or a failure.
BIN=$1; SET=$2; OUT=$3; TAG=$4; N=$5; SEED=$6; J=$7
mkdir -p "$OUT" && cd "$OUT" || exit 3
for j in $(seq 0 $((J - 1))); do
  s=$((SEED + j))
  ( /usr/bin/time -f "TIME tag=$TAG seed=$s events=$N wall=%e user=%U" "$BIN" $N $s ${TAG}_$s.csv $TAG 443 "$SET" 1 > ${TAG}_$s.log 2>&1 ) &
done
wait
grep -h -E "^BATCH|^TIME|SETTINGS_LINE_REJECTED|INIT FAILED|cannot open" ${TAG}_*.log
exit 0
