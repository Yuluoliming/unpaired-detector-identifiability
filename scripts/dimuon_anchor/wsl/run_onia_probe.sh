#!/usr/bin/env bash
# Build and run the quarkonium gate experiment.
set -o pipefail
export PYTHIA8="$HOME/hep/pythia8"
SRC=/mnt/c/Users/AhrixMarin/Desktop/otus_rebirth/code/pythia/onia_probe.cc
BIN=/tmp/onia_probe
g++ -O2 -std=c++17 -o "$BIN" "$SRC" \
    -I"$PYTHIA8/include" -L"$PYTHIA8/lib" -lpythia8 \
    -Wl,-rpath,"$PYTHIA8/lib" 2>&1 | head -30 || exit 2
[ -x "$BIN" ] || { echo "COMPILE FAILED"; exit 2; }
"$BIN" 20000
echo DONE
