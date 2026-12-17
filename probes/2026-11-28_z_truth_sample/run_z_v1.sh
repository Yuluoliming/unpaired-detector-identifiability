#!/bin/bash
# Probe (sandbox): z_pythia_v1 with the fast 8 TeV settings.  Runs inside WSL.
# usage: wsl.exe bash <this file> <folder for the .bin files, /mnt/... path> <tag> <first seed> <jobs> <events per job> <parallel>
# Seeds of 2026-11-28 (sandbox): 73971001 (check against the earlier generator), 7397200x (16 jobs), 7397300x (32 jobs).
SRC="$(cd "$(dirname "$0")" && pwd)"
OUT="$1"; TAG="$2"; SEED0="$3"; NJOB="$4"; NEV="$5"; PAR="$6"
W=$HOME/ztruth_v1
mkdir -p "$W" "$OUT"
cp "$SRC/z_pythia_v1.cc" "$SRC/z_8tev_fast.txt" "$W/"
cd "$W"
g++ -O2 -std=c++17 -o z_pythia_v1 z_pythia_v1.cc -I$HOME/hep/pythia8/include -L$HOME/hep/pythia8/lib -lpythia8 -Wl,-rpath,$HOME/hep/pythia8/lib || exit 2
START=$(date +%s)
seq 1 "$NJOB" | xargs -P "$PAR" -I{} bash -c "./z_pythia_v1 $NEV \$(($SEED0 + {})) $W/${TAG}_\$(($SEED0 + {})).bin ${TAG}_\$(($SEED0 + {})) z_8tev_fast.txt > $W/${TAG}_\$(($SEED0 + {})).log 2>&1"
echo "$TAG: wall $(( $(date +%s) - START )) s for $NJOB x $NEV events, $PAR in parallel"
cat "$W"/${TAG}_*.log | grep BATCH | head -3 | cut -c1-200
cat "$W"/${TAG}_*.log | grep -c BATCH
cp "$W"/${TAG}_*.bin "$OUT"/
