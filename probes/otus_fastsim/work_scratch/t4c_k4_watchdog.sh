#!/bin/bash
# T4c K4 watchdog: stop every generator process at the production deadline.
# usage: t4c_k4_watchdog.sh <deadline_epoch>
set -u
DEADLINE=$1
BASE=/mnt/d/otus_program_data/otus_fastsim/priors/biased_v1
NOW=$(date +%s)
SLEEP=$((DEADLINE - NOW))
[ "$SLEEP" -gt 0 ] && sleep "$SLEEP"
pkill -f "[t]4c_onia_bias_gen"
sleep 20
pkill -9 -f "[t]4c_onia_bias_gen"
sleep 5
echo "PRODUCTION_STOPPED $(date -u +%Y-%m-%dT%H:%M:%SZ)" > $BASE/stopped.txt