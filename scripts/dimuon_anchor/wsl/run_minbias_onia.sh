#!/usr/bin/env bash
# Does Pythia minimum-bias contain the dimuon resonances?
set -o pipefail
P="$HOME/hep/pythia8"
SRC=/mnt/c/Users/AhrixMarin/Desktop/otus_rebirth/code/pythia/minbias_onia.cc
g++ -O2 -std=c++17 -o /tmp/minbias_onia "$SRC" \
    -I"$P/include" -L"$P/lib" -lpythia8 -Wl,-rpath,"$P/lib" || { echo COMPILE_FAILED; exit 2; }
/tmp/minbias_onia "${1:-200000}" 2>&1 \
  | grep -vE 'PYTHIA|Lund|authored|Problems|documentation|released|Beware|Copyright|main program|complete list|^\s*\*|^\s*\|'
echo DONE
