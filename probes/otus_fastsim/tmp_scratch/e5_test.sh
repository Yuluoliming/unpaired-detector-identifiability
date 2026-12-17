#!/bin/bash
set -e
P=/home/ahrixmarin/hep/pythia8
mkdir -p /home/ahrixmarin/t4_work
cp /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4_e5_ups1s_gen.cc /home/ahrixmarin/t4_work/t4_e5_ups1s_gen.cc
cd /home/ahrixmarin/t4_work
g++ -O2 -std=c++17 -o t4_e5_ups1s_gen t4_e5_ups1s_gen.cc -I"$P/include" -L"$P/lib" -lpythia8 -Wl,-rpath,"$P/lib"
echo COMPILED
echo "=== sha256 of generator sources ==="
sha256sum t4_e5_ups1s_gen.cc
sha256sum /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/pythia/zprior_v2.cc
echo "=== 20k test run ==="
/usr/bin/time -f "WALL %e s" ./t4_e5_ups1s_gen 20000 20261106 /home/ahrixmarin/t4_work/test_20k.csv test 2>&1 | tail -5
wc -l /home/ahrixmarin/t4_work/test_20k.csv
head -3 /home/ahrixmarin/t4_work/test_20k.csv
