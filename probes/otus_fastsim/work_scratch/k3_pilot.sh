#!/bin/bash
# T4c K3 pilot: 3 states x 6 bias parameter sets, 20000 events each, FSR off.
cd ~/t4c_work
W=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot
BIN=./t4c_onia_bias_gen
NEV=20000
declare -A SEED=( [443]=20261501 [100443]=20261601 [553]=20261701 )
TIM=$W/timings.txt
: > $TIM
for st in 443 100443 553; do
  for set in $W/set_${st}_*.txt; do
    tag=$(basename "$set" .txt); tag=${tag#set_${st}_}
    out=$W/gen_${st}_${tag}.csv
    log=$W/gen_${st}_${tag}.log
    (
      s=$(date +%s.%N)
      $BIN $NEV ${SEED[$st]} $out $tag $st $set 0 > $log 2>&1
      e=$(date +%s.%N)
      echo "$st $tag $(echo "$e - $s" | bc)" >> $TIM
    ) &
  done
done
wait
echo PILOT_DONE >> $W/status.txt
