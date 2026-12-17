#!/usr/bin/env bash
# One-command reproduction of every number that has a producer script in this
# checkout. The two producer scripts that were missing from the 2026-10-29
# package (two_routes.py and resolution_curve_mechanism.py) are now present; the
# analysis stage runs them instead of warning.
#
# Order matters. Each step checks that its input exists and fails loudly rather
# than silently skipping, which is the behaviour an earlier version got wrong (a
# region with zero usable bins produced a paper claim of the shape "J/psi + Z").
#
# Requirements: Python 3.10 with the packages in requirements.txt; for the
# generator steps, WSL with Madgraph5_aMC@NLO 3.5.8 and Pythia 8.318 as documented
# in /mnt/c/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/mc/00_mg5_pythia_setup.md. The CMS open-data files are NOT downloaded
# here; their DOI is 10.7483/OPENDATA.CMS.IQLN.DBT8 and /mnt/d/otus_program_data/dimuon_anchor/data/README.md documents
# the two files. /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/recon_root.py only inspects local copies.
#
# Usage:  bash reproduce.sh            # everything
#         bash reproduce.sh anchors    # one stage
set -euo pipefail
PY="${PY:-python}"

stage="${1:-all}"
run() { echo "==> $*"; "$@"; }

need() {
  [ -e "$1" ] || { echo "MISSING INPUT: $1" >&2; exit 2; }
}

# ---------------------------------------------------------------- 1. pairs
if [[ "$stage" == "all" || "$stage" == "pairs" ]]; then
  need /mnt/d/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/make_pairs.py --sign ss --out /mnt/d/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_ss_v1
fi

# ---------------------------------------------------------------- 2. anchors
if [[ "$stage" == "all" || "$stage" == "anchors" ]]; then
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/measure_anchor.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/measure_anchor.py --split=train
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/measure_anchor.py --split=test
fi

# ---------------------------------------------------------------- 3. training
# 700 steps, not 900: the delivered model and every arm the paper quotes were
# trained at the 700-step default, and a 900-step run produces a different
# model (v26 at 900 steps closes 20/36 where the shipped one closes 21/36).
if [[ "$stage" == "all" || "$stage" == "train" ]]; then
  need /mnt/d/otus_program_data/dimuon_anchor/hists/anchor_mass_hists.npz
  # the delivered model: 12 J/psi shape bins, no Z. The Z position arm is the
  # ablation below (`--regions jpsi,z`), not the delivered configuration.
  CFG="--components 2 --sig-hi-a 0.06 --sig-hi-bc 0.01 --mu-err 0.045 --w-skew 0 \
       --w-mean 200 --mean-limit-bc 0.002 --ftail 0.06"

  # the delivered model
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py --regions jpsi --steps 700 --n-pairs 200000 \
      $CFG --truth-source data --seed 0 --tag v26_meanlim
  # seed replication
  for s in 1 2; do
    run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py --regions jpsi --steps 700 --n-pairs 200000 \
        $CFG --truth-source data --seed "$s" --tag "v26_seed$s"
  done
  for s in 3 4 5; do
    run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py --regions jpsi --steps 700 --n-pairs 200000 \
        $CFG --truth-source data --seed "$s" --tag "v30_seed$s"
  done
  # the second truth route
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py --regions jpsi --steps 700 --n-pairs 200000 \
      $CFG --truth-source prior_rw --seed 0 --tag v29_prior
  # the Z ablation: the position bins restored
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py --regions jpsi,z --steps 700 --n-pairs 200000 \
      $CFG --truth-source data --seed 0 --tag v29_withz
  # the tail-budget sweep
  for ft in 0.02 0.04 0.08; do
    tag=$(echo "$ft" | sed 's/\.//')
    run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py --regions jpsi --steps 700 --n-pairs 200000 \
        $CFG --ftail "$ft" --truth-source data --seed 0 --tag "v29_ftail${tag}"
  done
  # the shape ablation: tight cap without the mean hinge
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py --regions jpsi --steps 700 --n-pairs 200000 \
      --components 2 --sig-hi-a 0.06 --sig-hi-bc 0.01 --mu-err 0.045 --w-skew 0 \
      --w-mean 0 --ftail 0.06 --truth-source data --seed 0 --tag v22_tight
fi

# ---------------------------------------------------------------- 4. closure
if [[ "$stage" == "all" || "$stage" == "closure" ]]; then
  need /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_meanlim.pt
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py \
      --ckpt /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_meanlim.pt \
      --kin-cap 16000000 --out /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim
  for t in v22_tight v26_seed1 v26_seed2 v30_seed3 v30_seed4 v30_seed5 \
           v29_prior v29_withz v29_ftail002 v29_ftail004 v29_ftail008; do
    run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py \
        --ckpt "/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_${t}.pt" \
        --kin-cap 16000000 --out "/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/${t}"
  done
fi

# ------------------------------------------------------------ 4b. event split
if [[ "$stage" == "all" || "$stage" == "split" ]]; then
  need /mnt/d/otus_program_data/dimuon_anchor/hists/anchor_mass_hists_train.npz
  need /mnt/d/otus_program_data/dimuon_anchor/hists/anchor_mass_hists_test.npz
  CFG="--components 2 --sig-hi-a 0.06 --sig-hi-bc 0.01 --mu-err 0.045 --w-skew 0 \
       --w-mean 200 --mean-limit-bc 0.002 --ftail 0.06"
  export ANCHOR_SUFFIX=_train KIN_SPLIT=train
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py --regions jpsi --steps 700 --n-pairs 200000 \
      $CFG --truth-source data --seed 0 --tag v31_split_train
  unset ANCHOR_SUFFIX KIN_SPLIT
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py \
      --ckpt /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v31_split_train.pt \
      --kin-cap 16000000 --split test --anchor-split test \
      --out /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v31_split_test
fi

# ---------------------------------------------------------------- 5. analyses
if [[ "$stage" == "all" || "$stage" == "analysis" ]]; then
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/closure_uncertainties.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/closure_with_statistics.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/two_routes.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/eta_slope.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fisher_rank.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/anchor_scaling.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/ensemble_bias.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/observable_gain.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/angle_residual.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/rochester_baseline.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/baseline_matched.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/baseline_benchmark.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/samesign_background.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/continuum_decomposition.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/resolution_curve_mechanism.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/z_prior_resolution.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/mass_independence_matched.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fwhm_systematics.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/common_mode_units.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/gauge_definition.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/q8_primary_endpoint.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/q14_error_budget.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/q14_covariance.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/anchor_background_order.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/background_order_closure.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/common_mode_closure_summary.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/coarse_cell_closure.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/coarse_cell_closure_4x2.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/systematics.py
fi

# ---------------------------------------------------------------- 6. figures
if [[ "$stage" == "all" || "$stage" == "figures" ]]; then
  for f in fig_extrapolation fig_mass_response fig_data_vs_prior \
           fig_identifiability fig_anchor_scaling fig_fisher; do
    run "$PY" "/mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/$f.py"
  done
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/make_budget_table.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/make_benchmark_table.py
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/make_closure_table.py
fi

# ---------------------------------------------------------------- 7. paper
if [[ "$stage" == "all" || "$stage" == "paper" ]]; then
  ( cd paper && pdflatex -interaction=nonstopmode main.tex >/dev/null \
              && pdflatex -interaction=nonstopmode main.tex >/dev/null )
  echo "==> /mnt/c/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf rebuilt"
fi

# ---------------------------------------------------------------- 8. manifest
if [[ "$stage" == "all" || "$stage" == "manifest" ]]; then
  run "$PY" /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/make_manifest.py
fi

echo "==> done"
