#!/bin/bash
# Probe (sandbox): compile the J/psi gun in WSL and make a small trial sample.  Runs inside WSL.
# usage (from Windows): wsl.exe bash <this file> <folder for the csv files, as a /mnt/... path> <events per job> <jobs>
# Seeds of the trial: 73760001 ... (sandbox seeds; a formal generation must not use them).
set -e
SRC="$(cd "$(dirname "$0")" && pwd)"
OUT="$1"; NEV="$2"; NJOB="$3"
W=$HOME/jpsi_gun_work
mkdir -p "$W" "$OUT"
cp "$SRC/jpsi_gun.cc" "$W/jpsi_gun.cc"
cd "$W"
g++ -O2 -std=c++17 -o jpsi_gun jpsi_gun.cc -I$HOME/hep/pythia8/include -L$HOME/hep/pythia8/lib -lpythia8 -Wl,-rpath,$HOME/hep/pythia8/lib
echo "compiled: $(sha256sum jpsi_gun.cc | cut -c1-16)"
T0=$(date +%s.%N)
for k in $(seq 1 "$NJOB"); do
  seed=$((73760000 + k))
  ./jpsi_gun "$NEV" "$seed" "$W/gun_$seed.csv" "gun_$seed" 6 150 2.7 1 > "$W/gun_$seed.log" 2>&1 &
done
wait
T1=$(date +%s.%N)
cat "$W"/gun_7376*.log | grep BATCH
echo "wall seconds for $NJOB jobs of $NEV events: $(echo "$T1 - $T0" | bc)"
cp "$W"/gun_7376*.csv "$OUT"/
ls -la "$OUT" | tail -n +2 | awk '{print $5, $9}'
