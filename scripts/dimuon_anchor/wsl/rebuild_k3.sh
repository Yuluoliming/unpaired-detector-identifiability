#!/usr/bin/env bash
# Rebuild the delivered model at k = 3 with the component flag actually working.
#
# v26 was trained while --components was dead, so it is k = 2 even though 3 was asked
# for. The new seed arms are genuinely k = 3. Rather than retrain the seeds downwards,
# train the delivered configuration at k = 3 and compare it with v26 on the gauge; the
# better one becomes the deliverable and the seed arms are already consistent with it.
set -u
PY="python"
run() { echo "=== $* ==="; "$@" 2>&1 | tail -2; }

run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py --regions jpsi --components 3 \
    --sig-hi-a 0.06 --sig-hi-bc 0.01 --mu-err 0.045 --w-skew 0 \
    --w-mean 200 --mean-limit-bc 0.002 --ftail 0.06 --truth-source data \
    --seed 0 --tag v28_k3
run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py --ckpt /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v28_k3.pt \
    --kin-cap 16000000 --out /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v28_k3

for t in v26_seed1 v26_seed2 v26_prior v26_withz; do
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py --ckpt "/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_${t}.pt" \
      --kin-cap 16000000 --out "/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/${t}"
done

echo "ARMS REBUILT"
