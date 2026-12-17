#!/usr/bin/env bash
P=$HOME/hep/pythia8
g++ -O2 -std=c++17 -o /tmp/printonia /mnt/c/Users/AhrixMarin/Desktop/otus_rebirth/code/pythia/print_onia_settings.cc -I$P/include -L$P/lib -lpythia8 -Wl,-rpath,$P/lib 2>&1 | head -10
/tmp/printonia 2>&1 | grep -vE "PYTHIA|Lund|authored|Problems|documentation|released|Beware|Copyright|main program|complete list|^\s*\*|^\s*\|"
echo DONE
