#!/usr/bin/env bash
# Build and run the Pythia8 Z->mumu smoke test.
set -o pipefail
export PYTHIA8="$HOME/hep/pythia8"
SRC=/mnt/c/Users/AhrixMarin/Desktop/otus_rebirth/code/pythia/zmm_smoke.cc
BIN=/tmp/zmm_smoke
echo "PYTHIA8=$PYTHIA8"
ls "$PYTHIA8/lib/libpythia8.so" "$PYTHIA8/include/Pythia8/Pythia.h" || exit 1
echo "--- compiling ---"
g++ -O2 -std=c++17 -o "$BIN" "$SRC" \
    -I"$PYTHIA8/include" -L"$PYTHIA8/lib" -lpythia8 \
    -Wl,-rpath,"$PYTHIA8/lib" 2>&1 | head -30
rc=$?
if [ $rc -ne 0 ] || [ ! -x "$BIN" ]; then echo "COMPILE FAILED rc=$rc"; exit 2; fi
echo "--- running 2000 events ---"
"$BIN" 2000
echo "DONE"
