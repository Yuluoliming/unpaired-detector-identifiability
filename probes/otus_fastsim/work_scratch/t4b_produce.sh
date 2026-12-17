#!/bin/bash
# T4b G3 production driver. Wave1 = J/psi + psi(2S); Wave2 = Upsilon(1S).
set -u
OUT=/mnt/d/otus_program_data/otus_fastsim/priors/fsr_v1
BIN=$HOME/t4b_work/t4b_onia_fsr_gen
mkdir -p "$OUT/raw/jpsi" "$OUT/raw/psi2s" "$OUT/raw/ups1s" "$OUT/logs"
cd "$HOME/t4b_work" || exit 1

run_batch() {
  local tag=$1 seed=$2 n=$3 state=$4 sub=$5
  local t0 t1
  t0=$(date +%s.%N)
  "$BIN" "$n" "$seed" "$OUT/raw/$sub/$tag.csv" "$tag" "$state" 1 > "$OUT/logs/$tag.log" 2>&1
  t1=$(date +%s.%N)
  echo "$tag $seed $n $state $sub $t0 $t1" >> "$OUT/timings.txt"
}

pids=()
echo "=== wave1 start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
for i in 0 1 2 3 4; do
  run_batch "jpsi_$(printf '%02d' "$i")" "$((20261201 + i))" 80000 443 jpsi &
  pids+=($!)
done
for i in $(seq 0 13); do
  run_batch "psi2s_$(printf '%02d' "$i")" "$((20261301 + i))" 150000 100443 psi2s &
  pids+=($!)
done
wait "${pids[@]}"
echo "=== wave1 done $(date -u +%Y-%m-%dT%H:%M:%SZ)"

pids=()
echo "=== wave2 start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
for i in $(seq 0 29); do
  run_batch "ups1s_$(printf '%02d' "$i")" "$((20261401 + i))" 1500000 553 ups1s &
  pids+=($!)
done
wait "${pids[@]}"
echo "=== wave2 done $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo DONE > "$OUT/DRIVER_DONE"
