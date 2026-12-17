#!/usr/bin/env bash
# Produce the physics priors with the dedicated onia production (628x faster
# than minimum bias) plus the WeakSingleBoson Z sample.
set -o pipefail
P="$HOME/hep/pythia8"
SRC=/mnt/c/Users/AhrixMarin/Desktop/otus_rebirth/code/pythia/zprior_v2.cc
OUT=/mnt/c/Users/AhrixMarin/Desktop/otus_rebirth/work/zpriors/zwriter_v2.csv
mkdir -p "$(dirname "$OUT")"
g++ -O2 -std=c++17 -o /tmp/zprior_v2 "$SRC" \
    -I"$P/include" -L"$P/lib" -lpythia8 -Wl,-rpath,"$P/lib" || { echo COMPILE_FAILED; exit 2; }
echo "running: ${1:-2000000} onia events + ${2:-200000} Z events, cap ${4:-300000}"
time /tmp/zprior_v2 "${1:-2000000}" "${2:-200000}" "$OUT" "${4:-300000}" 2>&1 \
  | grep -vE 'authored|Problems|documentation|released|Beware|Copyright|main program|complete list|^\s*\*|^\s*\|'
echo "--- output ---"
wc -l "$OUT"
head -3 "$OUT"
echo DONE
