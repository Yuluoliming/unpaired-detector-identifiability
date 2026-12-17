#!/bin/bash
# probe 2026-12-03: builds zp_pythia.cc (PYTHIA 8.318 in $HOME/hep/pythia8) and generates 200,000 events per Z' mass.
# usage: wsl bash gen_zprime.sh   (run from this directory through /mnt/c/...)
set -e
HERE=/mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-03_zprime_extrapolation
DATA=/mnt/d/otus_program_data/ZP_probe
W=$HOME/zp_work; mkdir -p $W $DATA; cp $HERE/zp_pythia.cc $HERE/zp_*.txt $W/; cd $W
g++ -O2 -std=c++17 -o zp_pythia zp_pythia.cc -I$HOME/hep/pythia8/include -L$HOME/hep/pythia8/lib -lpythia8 -Wl,-rpath,$HOME/hep/pythia8/lib
./zp_pythia 20000 76090001 $W/smoke.bin smoke zp_1000.txt 3.5 2.4 | tail -1 > $HERE/gen_smoke.log
for spec in "500 76100001" "1000 76200001" "2000 76300001"; do
  set -- $spec
  ./zp_pythia 200000 $2 $DATA/zp_$1_$2.bin zp$1 zp_$1.txt 3.5 2.4 | grep BATCH | tee -a $HERE/gen_formal.log &
done
wait
$HOME/hep/pythia8/bin/pythia8-config --version 2>/dev/null > $HERE/pythia_version.txt || grep -h "PYTHIA_VERSION\b" $HOME/hep/pythia8/include/Pythia8/Pythia.h | head -2 > $HERE/pythia_version.txt
