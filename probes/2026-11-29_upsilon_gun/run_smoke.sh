#!/bin/bash
set -e
cd /mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/2026-11-29_upsilon_gun
mkdir -p "$HOME/ups_work"
g++ -O2 -std=c++17 -o "$HOME/ups_work/upsilon_gun" upsilon_gun.cc -I"$HOME/hep/pythia8/include" -L"$HOME/hep/pythia8/lib" -lpythia8 -Wl,-rpath,"$HOME/hep/pythia8/lib"
ls -l "$HOME/ups_work/upsilon_gun"
for s in 73760002 73760003 73760004; do
  "$HOME/ups_work/upsilon_gun" 20000 $s "$HOME/ups_work/up_$s.bin" "seed$s" 9 150 2.7 1 4 3.5 2.4 0
done
ls -l "$HOME/ups_work"