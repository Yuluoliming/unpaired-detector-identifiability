#!/usr/bin/env bash
# Measure the dedicated quarkonium-production yield vs the minimum-bias baseline.
set -o pipefail
P="$HOME/hep/pythia8"
SRC=/mnt/c/Users/AhrixMarin/Desktop/otus_rebirth/code/pythia/onia_yield_probe.cc
g++ -O2 -std=c++17 -o /tmp/onia_yield "$SRC" \
    -I"$P/include" -L"$P/lib" -lpythia8 -Wl,-rpath,"$P/lib" || { echo COMPILE_FAILED; exit 2; }
/tmp/onia_yield "${1:-20000}" 2>&1 \
  | grep -vE 'authored|Problems|documentation|released|Beware|Copyright|main program|complete list|^\s*\*|^\s*\|' \
  | grep -E '##########|-> |Error|error|Warning|abort|not available|unknown'
echo DONE
