#!/bin/bash
# Probe (sandbox seed 73970001): MadGraph5_aMC@NLO 3.5.8 at leading order, p p > mu+ mu- at 8 TeV, 50 < m < 150 GeV,
# no cuts on the muons, parton level only (no shower).  Runs inside WSL.  Timing is printed.
# usage: wsl.exe bash <this file> <folder for the output, /mnt/... path>
SRC="$(cd "$(dirname "$0")" && pwd)"
OUT="$1"
mkdir -p "$OUT"
cp "$SRC/mg5_z_lo_8tev.txt" $HOME/hep/mg5_runs/mg5_z_lo_8tev.txt
cd $HOME/hep/mg5_runs
START=$(date +%s)
python3 $HOME/hep/mg5amcnlo/bin/mg5_aMC mg5_z_lo_8tev.txt > mg5_z_lo_8tev.log 2>&1
echo "MG5 exit $? ; wall $(( $(date +%s) - START )) s"
grep -i "cross-section\|nb of events\|error" mg5_z_lo_8tev.log | tail -6
ls -l z_lo_8tev_probe/Events/run_01/ 2>/dev/null
grep -E "^ +23 |^DECAY +23 " z_lo_8tev_probe/Cards/param_card.dat
cp z_lo_8tev_probe/Events/run_01/unweighted_events.lhe.gz "$OUT/mg5_z_lo_8tev.lhe.gz" && echo copied
