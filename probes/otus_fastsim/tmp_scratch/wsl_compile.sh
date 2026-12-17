#!/bin/bash
P=/home/ahrixmarin/hep/pythia8
cp /mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/t4_onia_probe.cc /tmp/t4_onia_probe.cc
g++ -O2 -std=c++17 -o /tmp/t4_onia_probe /tmp/t4_onia_probe.cc -I"$P/include" -L"$P/lib" -lpythia8 -Wl,-rpath,"$P/lib" 2>&1 | tail -5 && echo COMPILED
echo "=== run ==="
/tmp/t4_onia_probe 20000 2>&1 | tail -60
echo "=== Onia keys from OniaProcesses.xml ==="
grep -oE 'name="Onia:[^"]*"' $P/share/Pythia8/xmldoc/OniaProcesses.xml | sort -u | head -60
