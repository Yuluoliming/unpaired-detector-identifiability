#!/bin/bash
set -e
cd ~/t4c_work 2>/dev/null || { mkdir -p ~/t4c_work; cd ~/t4c_work; }
P=~/hep/pythia8
g++ -O2 -std=c++17 -o t4c_probe /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4c_probe.cc -I$P/include -L$P/lib -lpythia8 -Wl,-rpath,$P/lib
echo COMPILED
