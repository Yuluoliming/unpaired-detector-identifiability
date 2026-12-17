#!/bin/bash
# Known answer for jpsi_gen_v2: with the same seed and settings its output is byte-identical to the base's.
# Case 1: the settings of the 2026-11-07 run (low pT, where the base is fast), 3000 events, two seeds.
# Case 2: a trial setting at high pT, 60 events, with a time limit on the base.
W=/mnt/c/Users/AhrixMarin/Desktop/otus_program
P=$W/probes/2026-11-24_jpsi_sample
set -e
mkdir -p ~/jpsi2_work/identity && cd ~/jpsi2_work/identity && rm -f *
g++ -O2 -std=c++17 -o ../gen_v2 $P/gen/jpsi_gen_v2.cc -I$HOME/hep/pythia8/include -L$HOME/hep/pythia8/lib -lpythia8 -Wl,-rpath,$HOME/hep/pythia8/lib
OLD=/mnt/d/otus_program_data/otus_fastsim/priors/biased_v1/settings/set_443_pow2_ref6.txt
for s in 73712001 73712002; do
  ( /usr/bin/time -f "base low seed=$s user=%U" ../gen 3000 $s base_$s.csv id 443 $OLD 1 > base_$s.log 2>&1 ) &
  ( /usr/bin/time -f "v2   low seed=$s user=%U" ../gen_v2 3000 $s v2_$s.csv id 443 $OLD 1 > v2_$s.log 2>&1 ) &
done
( /usr/bin/time -f "base high user=%U" timeout 900 ../gen 60 73712003 base_high.csv id 443 $P/settings/t1e8_min18_pow2.txt 1 > base_high.log 2>&1 ) &
( /usr/bin/time -f "v2   high user=%U" ../gen_v2 60 73712003 v2_high.csv id 443 $P/settings/t1e8_min18_pow2.txt 1 > v2_high.log 2>&1 ) &
wait
{
for s in 73712001 73712002; do
  cmp base_$s.csv v2_$s.csv && echo "IDENTICAL low seed=$s rows=$(($(wc -l < v2_$s.csv) - 1))"
  diff <(grep BATCH base_$s.log) <(grep BATCH v2_$s.log) > /dev/null && echo "BATCH line identical seed=$s"
done
cmp base_high.csv v2_high.csv && echo "IDENTICAL high rows=$(($(wc -l < v2_high.csv) - 1))"
grep -h "user=" *.log
grep -h BATCH v2_high.log base_high.log
} 2>&1 | tee $P/gen/identity_result.txt
