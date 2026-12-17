#!/usr/bin/env bash
# The last uncertainty term: the tail budget, on the delivered configuration.
#
# The old sweep was run on the v17 configuration, so its 13-30 range describes a model
# that is no longer shipped. Rebuild at f_tail = 0.02, 0.04 and 0.08 around the delivered
# 0.06, with the tight angular cap and the mean-residual hinge in place.
set -u
PY="python"
run() { echo "=== $* ==="; "$@" 2>&1 | tail -2; }

CFG="--components 2 --sig-hi-a 0.06 --sig-hi-bc 0.01 --mu-err 0.045 --w-skew 0 \
     --w-mean 200 --mean-limit-bc 0.002 --truth-source data --seed 0"

for ft in 002 004 008; do
  f=$(echo "$ft" | sed 's/^0/0./')
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py --regions jpsi $CFG \
      --ftail "$f" --tag "v29_ftail${ft}"
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py --ckpt "/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v29_ftail${ft}.pt" \
      --kin-cap 16000000 --out "/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_ftail${ft}"
done
echo "TAIL SWEEP DONE"
