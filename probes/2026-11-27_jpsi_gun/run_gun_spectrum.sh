#!/bin/bash
# Probe (sandbox): gun samples with a chosen pT spectrum.  Runs inside WSL.
# usage: wsl.exe bash <this file> <folder for csv, /mnt/... path> <events per job> <jobs> <first seed> <ptMin> <ptPow> <tag>
# Seeds used on 2026-11-27: 73760001 (check of the default), 73770001.., 73780001.., 73790001.. (sandbox seeds).
set -e
SRC="$(cd "$(dirname "$0")" && pwd)"
OUT="$1"; NEV="$2"; NJOB="$3"; SEED0="$4"; PTMIN="$5"; POW="$6"; TAG="$7"
W=$HOME/jpsi_gun_work
mkdir -p "$W" "$OUT"
cp "$SRC/jpsi_gun.cc" "$W/jpsi_gun.cc"
cd "$W"
g++ -O2 -std=c++17 -o jpsi_gun jpsi_gun.cc -I$HOME/hep/pythia8/include -L$HOME/hep/pythia8/lib -lpythia8 -Wl,-rpath,$HOME/hep/pythia8/lib
rm -f "$W"/${TAG}_*.csv "$W"/${TAG}_*.log
for k in $(seq 1 "$NJOB"); do
  seed=$((SEED0 + k))
  ./jpsi_gun "$NEV" "$seed" "$W/${TAG}_$seed.csv" "${TAG}_$seed" "$PTMIN" 150 2.7 1 "$POW" > "$W/${TAG}_$seed.log" 2>&1 &
done
wait
cat "$W"/${TAG}_*.log | grep BATCH
cp "$W"/${TAG}_*.csv "$OUT"/
rm -f "$W"/${TAG}_*.csv
