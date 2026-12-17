#!/bin/bash
# T4c K4 production chain: one process running batches of one (state, subset) until
# the production deadline.  Seeds are shared between the nofsr and fsr subsets:
# chain j uses seed_base + j + m*n_chains, m = 0,1,2,...
# usage: t4c_k4_chain.sh <state> <subset> <chain> <n_chains> <seed_base> <n_events> <deadline_epoch>
set -u
STATE=$1; SUBSET=$2; CHAIN=$3; NCH=$4; SEED0=$5; NEV=$6; DEADLINE=$7
BASE=/mnt/d/otus_program_data/otus_fastsim/priors/biased_v1
BIN=$HOME/t4c_work/t4c_onia_bias_gen
SETTINGS=$(ls $BASE/settings/set_$STATE"_pow"*"_ref"*.txt | head -n 1)
QED=0; [ "$SUBSET" = "fsr" ] && QED=1
DIR=$BASE/raw/$STATE"_"$SUBSET
mkdir -p "$DIR/logs"
m=0
while true; do
  NOW=$(date +%s)
  REM=$((DEADLINE - NOW))
  if [ "$REM" -lt 420 ]; then
    echo "CHAIN_DONE state=$STATE subset=$SUBSET chain=$CHAIN batches=$m utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> $BASE/chains_done.txt
    break
  fi
  SEED=$((SEED0 + CHAIN + m*NCH))
  TAG=$STATE"_"$SUBSET"_c"$CHAIN"_"$SEED
  OUT=$DIR/$TAG.csv
  LOG=$DIR/logs/c$CHAIN"_"$SEED.log
  T0=$(date +%s)
  $BIN $NEV $SEED "$OUT" "$TAG" $STATE "$SETTINGS" $QED > "$LOG" 2>&1
  RC=$?
  T1=$(date +%s)
  echo "$STATE $SUBSET $CHAIN $SEED $NEV $T0 $T1 $RC" >> $BASE/timings.txt
  if [ $RC -ne 0 ]; then
    echo "CHAIN_FAIL state=$STATE subset=$SUBSET chain=$CHAIN seed=$SEED rc=$RC" >> $BASE/chains_done.txt
    break
  fi
  m=$((m+1))
done