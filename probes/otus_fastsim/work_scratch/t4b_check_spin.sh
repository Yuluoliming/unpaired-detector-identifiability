#!/bin/bash
set -e
P=~/hep/pythia8
g++ -O2 -std=c++17 -o ~/t4b_work/t4b_check_spin /mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/t4b_check_spin.cc -I"$P/include" -L"$P/lib" -lpythia8 -Wl,-rpath,"$P/lib"
~/t4b_work/t4b_check_spin
echo "=== HadronLevel decayAll call ==="
grep -rn "decayAll\|decayPtr" ~/hep/pythia8318/src/HadronLevel.cc | head -10
echo "=== ParticleDecays decay() signature ==="
grep -n "bool ParticleDecays::decay" ~/hep/pythia8318/src/ParticleDecays.cc
