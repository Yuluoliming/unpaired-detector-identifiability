#!/bin/bash
# Probe (sandbox): gun samples that also store the J/psi's pT and y before the decay.  Runs inside WSL.
# usage: wsl.exe bash <this file> <folder for the .bin files, /mnt/... path> <tag> <first seed> <jobs> <events per job> <ptMin> <ptPow>
# Each job: pT from ptMin to 150 GeV as pT^-ptPow, |y| < 2.7, radiation on, muons kept if pT > 3.5 and |eta| < 2.4.
# Seeds of 2026-11-27 (sandbox seeds): 7381xxxx sample A, 7382xxxx sample B; 73760001 for the check against jpsi_gun.
set -e
SRC="$(cd "$(dirname "$0")" && pwd)"
OUT="$1"; TAG="$2"; SEED0="$3"; NJOB="$4"; NEV="$5"; PTMIN="$6"; POW="$7"
W=$HOME/jpsi_gun_v2_work
mkdir -p "$W" "$OUT"
cp "$SRC/jpsi_gun_v2.cc" "$W/jpsi_gun_v2.cc"
cd "$W"
g++ -O2 -std=c++17 -o jpsi_gun_v2 jpsi_gun_v2.cc -I$HOME/hep/pythia8/include -L$HOME/hep/pythia8/lib -lpythia8 -Wl,-rpath,$HOME/hep/pythia8/lib
rm -f "$W"/${TAG}_*.bin "$W"/${TAG}_*.log
seq 1 "$NJOB" | xargs -P 8 -I{} bash -c "./jpsi_gun_v2 $NEV \$(($SEED0 + {})) $W/${TAG}_\$(($SEED0 + {})).bin ${TAG}_\$(($SEED0 + {})) $PTMIN 150 2.7 1 $POW 3.5 2.4 > $W/${TAG}_\$(($SEED0 + {})).log 2>&1"
cat "$W"/${TAG}_*.log | grep BATCH
cp "$W"/${TAG}_*.bin "$OUT"/
rm -f "$W"/${TAG}_*.bin
