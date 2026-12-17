#!/usr/bin/env bash
# Shower the continuum LHE with Pythia and store it as a SEPARATE, labelled
# component -- never mixed into the signal file (the neighbour's rule).
set -o pipefail
P="$HOME/hep/pythia8"
SRC=/mnt/c/Users/AhrixMarin/Desktop/otus_rebirth/code/pythia/lhe_to_prior.cc
LHE_GZ="$HOME/hep/mg5_runs/z_continuum/Events/run_01/unweighted_events.lhe.gz"
LHE=/tmp/z_continuum.lhe
OUT=/mnt/c/Users/AhrixMarin/Desktop/otus_rebirth/work/zpriors/continuum_z.csv

[ -s "$LHE" ] || gunzip -c "$LHE_GZ" > "$LHE" || exit 2
g++ -O2 -std=c++17 -o /tmp/lhe_to_prior "$SRC" -I"$P/include" -L"$P/lib" \
    -lpythia8 -Wl,-rpath,"$P/lib" || exit 3
/tmp/lhe_to_prior "$LHE" "$OUT" continuum_z 2>&1 | grep -E 'QED radiation|read '
ls -lh "$OUT"
python3 - <<'PY'
import numpy as np
m = np.loadtxt("/mnt/c/Users/AhrixMarin/Desktop/otus_rebirth/work/zpriors/continuum_z.csv",
               delimiter=",", skiprows=1, usecols=1)
print(f"  continuum pairs: {m.size:,}   median {np.median(m):.2f} GeV   "
      f"16-84% {np.percentile(m,16):.1f}-{np.percentile(m,84):.1f} GeV")
PY
echo DONE
