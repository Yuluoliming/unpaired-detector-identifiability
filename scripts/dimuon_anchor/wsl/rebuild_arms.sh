#!/usr/bin/env bash
# Regenerate every supporting arm on the v26 configuration.
#
# The delivered model moved from v17 (sig_hi 0.35, no mean bound) to v26 (0.01, hinge).
# The paper's supporting measurements -- seed scatter, truth-route agreement, the Z
# ablation -- were all computed on the old configuration, so the paper currently mixes
# two models. This rebuilds them all with the delivered settings.
set -u
PY="python"
run() { echo "=== $* ==="; "$@" 2>&1 | tail -3; }

# seed scatter: two more seeds, delivered configuration
for s in 1 2; do
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py --regions jpsi --components 3 \
      --sig-hi-a 0.06 --sig-hi-bc 0.01 --mu-err 0.045 --w-skew 0 \
      --w-mean 200 --mean-limit-bc 0.002 --ftail 0.06 --truth-source data \
      --seed "$s" --tag "v26_seed${s}"
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py --ckpt "/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_seed${s}.pt" \
      --kin-cap 16000000 --out "/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_seed${s}"
done

# the perturbed truth route
run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py --regions jpsi --components 3 \
    --sig-hi-a 0.06 --sig-hi-bc 0.01 --mu-err 0.045 --w-skew 0 \
    --w-mean 200 --mean-limit-bc 0.002 --ftail 0.06 --truth-source prior_rw \
    --tag v26_prior
run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py --ckpt /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_prior.pt \
    --kin-cap 16000000 --out /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_prior

# the Z ablation: same settings but with the Z position bins restored
run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py --regions jpsi,z --components 3 \
    --sig-hi-a 0.06 --sig-hi-bc 0.01 --mu-err 0.045 --w-skew 0 \
    --w-mean 200 --mean-limit-bc 0.002 --ftail 0.06 --truth-source data \
    --tag v26_withz
run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py --ckpt /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_withz.pt \
    --kin-cap 16000000 --out /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_withz

echo "ALL ARMS DONE"
