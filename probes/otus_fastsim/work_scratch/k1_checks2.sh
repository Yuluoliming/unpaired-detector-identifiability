#!/bin/bash
cd ~/t4c_work
g++ -O2 -std=c++17 -o t4c_k1_statecheck2 /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4c_k1_statecheck2.cc -I$HOME/hep/pythia8/include -L$HOME/hep/pythia8/lib -lpythia8 -Wl,-rpath,$HOME/hep/pythia8/lib || exit 1
P=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot
OUT=/mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/k1_checks2.txt
: > $OUT
./t4c_k1_statecheck2 10000 20261501 443    $P/set_443_unbiased.txt    1 2>/dev/null | grep -E "^(CHECK|DIRECT|DECAY|LOWMASS|PHOTONS)" > $OUT.jpsi &
./t4c_k1_statecheck2 10000 20261601 100443 $P/set_100443_unbiased.txt 1 2>/dev/null | grep -E "^(CHECK|DIRECT|DECAY|LOWMASS|PHOTONS)" > $OUT.psi2s &
./t4c_k1_statecheck2 10000 20261701 553    $P/set_553_unbiased.txt    1 2>/dev/null | grep -E "^(CHECK|DIRECT|DECAY|LOWMASS|PHOTONS)" > $OUT.ups1s &
wait
cat $OUT.jpsi $OUT.psi2s $OUT.ups1s > $OUT
rm -f $OUT.jpsi $OUT.psi2s $OUT.ups1s
echo CHECKS2_DONE >> $OUT
