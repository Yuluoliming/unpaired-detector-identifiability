#!/usr/bin/env bash
# Test the correct dedicated quarkonium production keys.
set -o pipefail
P="$HOME/hep/pythia8"
SRC=/mnt/c/Users/AhrixMarin/Desktop/otus_rebirth/code/pythia/onia_keys_probe.cc
g++ -O2 -std=c++17 -o /tmp/onia_keys "$SRC" \
    -I"$P/include" -L"$P/lib" -lpythia8 -Wl,-rpath,"$P/lib" || { echo COMPILE_FAILED; exit 2; }
/tmp/onia_keys "${1:-20000}" 2>&1 \
  | grep -E '#####|J/psi/evt|INIT FAILED|Error in|not found'
echo DONE
