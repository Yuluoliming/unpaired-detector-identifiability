#!/usr/bin/env bash
# Shower the MG5 LHE with Pythia 8 and dump the muon-pair prior.
set -o pipefail
P="$HOME/hep/pythia8"
SRC=/mnt/c/Users/AhrixMarin/Desktop/otus_rebirth/code/pythia/lhe_to_prior.cc
LHE_GZ="$HOME/hep/mg5_runs/z_smoke/Events/run_01/unweighted_events.lhe.gz"
LHE=/tmp/z_mg5_events.lhe
# Pythia's LHE reader wants plain text; Beams:LHEF does not transparently gunzip.
if [ ! -s "$LHE" ]; then
  gunzip -c "$LHE_GZ" > "$LHE" || { echo "GUNZIP FAILED"; exit 4; }
fi
ls -lh "$LHE"
OUT=/mnt/c/Users/AhrixMarin/Desktop/otus_rebirth/work/zpriors/mg5_pythia_z.csv
g++ -O2 -std=c++17 -o /tmp/lhe_to_prior "$SRC" \
    -I"$P/include" -L"$P/lib" -lpythia8 -Wl,-rpath,"$P/lib" || { echo COMPILE_FAILED; exit 2; }
[ -f "$LHE" ] || { echo "MISSING LHE: $LHE"; exit 3; }
/tmp/lhe_to_prior "$LHE" "$OUT" z 2>&1 \
  | grep -vE 'authored|Problems|documentation|released|Beware|Copyright|main program|complete list|^\s*\*|^\s*\|'
echo "--- output ---"
wc -l "$OUT"
head -3 "$OUT"
echo DONE
