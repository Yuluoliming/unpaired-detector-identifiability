#!/usr/bin/env bash
set -o pipefail
P="$HOME/hep/pythia8"
SRC=/mnt/c/Users/AhrixMarin/Desktop/otus_rebirth/code/pythia/lhe_to_prior.cc
LHE=/tmp/z_mg5_events.lhe
[ -s "$LHE" ] || gunzip -c "$HOME/hep/mg5_runs/z_smoke/Events/run_01/unweighted_events.lhe.gz" > "$LHE"
g++ -O2 -std=c++17 -o /tmp/lhe_to_prior "$SRC" -I"$P/include" -L"$P/lib" -lpythia8 -Wl,-rpath,"$P/lib" || exit 2
for mode in qed noqed; do
  /tmp/lhe_to_prior "$LHE" "/tmp/z_${mode}.csv" z "$mode" 2>&1 | grep -E 'QED radiation|read ' 
done
python3 - <<'PY'
import numpy as np
for mode in ("qed","noqed"):
    m=np.loadtxt(f"/tmp/z_{mode}.csv",delimiter=",",skiprows=1,usecols=1)
    print(f"  {mode:6s} n={m.size:6d} median={np.median(m):.4f} mean={m.mean():.4f} "
          f"frac<88GeV={(m<88).mean():.4f}")
PY
echo DONE
