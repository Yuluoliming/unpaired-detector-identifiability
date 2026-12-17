#!/usr/bin/env bash
# Build and run the z-space truth-prior generator (Pythia, run directly in WSL).
#   arg1 = number of minimum-bias events (quarkonia)
#   arg2 = number of Z -> mu+ mu- events
#   arg3 = output CSV path on the Windows side (via /mnt/c)
set -o pipefail
P="$HOME/hep/pythia8"
SRC=/mnt/c/Users/AhrixMarin/Desktop/otus_rebirth/code/pythia/zspace_prior.cc
OUT=${3:-/mnt/c/Users/AhrixMarin/Desktop/otus_rebirth/work/zpriors/zwriter_raw.csv}
mkdir -p "$(dirname "$OUT")"
g++ -O2 -std=c++17 -o /tmp/zspace_prior "$SRC" \
    -I"$P/include" -L"$P/lib" -lpythia8 -Wl,-rpath,"$P/lib" || { echo COMPILE_FAILED; exit 2; }
echo "running: ${1:-2000000} min-bias + ${2:-200000} Z events"
time /tmp/zspace_prior "${1:-2000000}" "${2:-200000}" "$OUT" 2>&1 \
  | grep -vE 'PYTHIA|Lund|authored|Problems|documentation|released|Beware|Copyright|main program|complete list|^\s*\*|^\s*\|'
echo "--- output ---"
wc -l "$OUT"
head -3 "$OUT"
echo DONE
