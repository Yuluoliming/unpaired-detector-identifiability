#!/bin/bash
set -e
P=~/hep/pythia8
SRC=/mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4b_onia_fsr_gen.cc
mkdir -p ~/t4b_work
g++ -O2 -std=c++17 -o ~/t4b_work/t4b_onia_fsr_gen $SRC -I"$P/include" -L"$P/lib" -lpythia8 -Wl,-rpath,"$P/lib"
echo BUILD_OK
sha256sum $SRC ~/t4b_work/t4b_onia_fsr_gen
