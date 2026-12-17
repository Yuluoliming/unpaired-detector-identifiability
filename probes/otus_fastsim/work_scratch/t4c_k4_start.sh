#!/bin/bash
# T4c K4 launcher: starts one chain process per plan line and a watchdog that stops
# all generator processes at the deadline.
# usage: t4c_k4_start.sh <wall_seconds>
set -u
WALL=${1:-25200}
BASE=/mnt/d/otus_program_data/otus_fastsim/priors/biased_v1
T0=$(date +%s)
DEADLINE=$((T0 + WALL))
echo "$T0" > $BASE/launch_epoch.txt
date -u +%Y-%m-%dT%H:%M:%SZ > $BASE/launch_utc.txt
echo "DEADLINE $DEADLINE $(date -u -d @$DEADLINE +%Y-%m-%dT%H:%M:%SZ)" > $BASE/deadline.txt
: > $BASE/chains_done.txt
: > $BASE/timings.txt
while read -r STATE SUBSET CHAIN NCH SEED0 NEV; do
  setsid nohup bash /mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/t4c_k4_chain.sh "$STATE" "$SUBSET" "$CHAIN" "$NCH" "$SEED0" "$NEV" "$DEADLINE" \
      > /dev/null 2>&1 &
  sleep 0.4
done < $BASE/plan.txt
setsid nohup bash /mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/t4c_k4_watchdog.sh "$DEADLINE" > /dev/null 2>&1 &
sleep 5
echo "STARTED $(date -u +%Y-%m-%dT%H:%M:%SZ) procs=$(pgrep -fc '[t]4c_onia_bias_gen')"