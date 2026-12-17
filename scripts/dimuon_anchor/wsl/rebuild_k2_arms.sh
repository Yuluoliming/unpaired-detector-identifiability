#!/usr/bin/env bash
# The supporting arms must share the delivered architecture.
#
# The delivered model is k = 2 (v26: it was trained while --components was dead, and k=3
# measured worse anyway -- W1 gauge 1.21 against 0.30). The first rebuild produced k = 3
# arms, so their seed spread and truth-route difference describe a different model than
# the one shipped. Rebuild all four at k = 2.
set -u
PY="python"
run() { echo "=== $* ==="; "$@" 2>&1 | tail -2; }

CFG="--components 2 --sig-hi-a 0.06 --sig-hi-bc 0.01 --mu-err 0.045 --w-skew 0 \
     --w-mean 200 --mean-limit-bc 0.002 --ftail 0.06"

for s in 1 2; do
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py --regions jpsi $CFG \
      --truth-source data --seed "$s" --tag "v29_seed${s}"
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py --ckpt "/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v29_seed${s}.pt" \
      --kin-cap 16000000 --out "/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_seed${s}"
done

run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py --regions jpsi $CFG \
    --truth-source prior_rw --tag v29_prior
run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py --ckpt /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v29_prior.pt \
    --kin-cap 16000000 --out /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_prior

run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py --regions jpsi,z $CFG \
    --truth-source data --tag v29_withz
run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py --ckpt /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v29_withz.pt \
    --kin-cap 16000000 --out /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_withz

echo "K2 ARMS DONE"
