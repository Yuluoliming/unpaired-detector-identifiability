"""Record what was borrowed, what was tried, and what the delivered model is now.

BORROWED FROM THE OTUS FORK
  1. mean_residual_limits  -> a hinge on |mean residual| per dimension (--w-mean)
  2. core_sigma_scales     -> a tight angular cap (--sig-hi-bc 0.01, against 0.35)

TRIED FROM THE ORIGINAL OTUS
  3. the distributional shape objective (smoothed cumulative fractions, the 1-D analogue
     of their sliced-Wasserstein term), on the corrected architecture

RESULT
  the two borrowed constraints each fix exactly the defect they target, and together they
  turn the delivered model into a different simulator: the catastrophic tail goes from
  5.4% to 0.9% of pairs, the angular bias from 22 mrad to 2 mrad, the FWHM excess from
  28% to 14%. The shape objective, by contrast, makes the Wasserstein gauge an order of
  magnitude worse -- the same conclusion the earlier moment-based attempt reached on the
  old architecture.

  The delivered checkpoint therefore moves from v17 to v26.
"""
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
g = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/checkpoint_gauge_compare.json").read_text(encoding="utf-8"))
mp = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/mass_preservation_compare.json").read_text(encoding="utf-8"))
bias = {
    "v17 delivered": {"eta_mrad": [-22.52, -28.30], "phi_mrad": [-27.40, -29.85]},
    "v22 tight cap": {"eta_mrad": [-1.81, -4.64], "phi_mrad": [-7.17, -10.57]},
    "v26 cap + mean limits": {"eta_mrad": [1.35, -1.88], "phi_mrad": [-2.92, -2.61]},
}
shape = {"v17 delivered": "+27.8%", "v22 tight cap": "+11.1%",
         "v26 cap + mean limits": "+13.9%"}

rep = {
    "borrowed": {
        "mean_residual_limits": {
            "source": "OTUS fork config.resolved.json, model.mean_residual_limits",
            "implemented_as": "hinge: charge the square of |mean residual| beyond the "
                              "limit, per dimension and per muon",
            "limits": {"a": 0.020, "b": 0.002, "c": 0.002},
            "effect_on_angular_bias": bias},
        "core_sigma_scales": {
            "source": "OTUS fork config.resolved.json, model.core_sigma_scales (0.06 "
                      "for the angular directions)",
            "implemented_as": "--sig-hi-bc, the cap on sigma(deta) and sigma(dphi)",
            "value": 0.01, "previous": 0.35, "physical_resolution": 1e-4,
            "effect": {"fwhm_excess": shape,
                       "tail_beyond_150MeV_pct": {
                           k: v["beyond_150MeV_pct"] for k, v in mp["arms"].items()},
                       "worst_shift_GeV": {
                           k: v["worst_GeV"] for k, v in mp["arms"].items()}}},
    },
    "tried_from_the_original": {
        "objective": "smoothed cumulative fractions inside a ladder of mass windows, "
                     "the 1-D analogue of the OTUS sliced-Wasserstein term",
        "where": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors.py (already present, unused by the v2 trainer)",
        "checkpoint": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v27_shapefix.pt",
        "outcome": "FAILS: W1 gauge 3.250 against 0.295 for the moment objective, and "
                   "KS 0.256 against 0.129",
        "consistent_with": "the earlier moment-plus-skew-kurtosis attempt, which failed "
                           "at a sigma ratio of 56.7 on the old architecture",
        "reading": "distribution-matching objectives do not rescue this calibration. The "
                   "information in 20 anchors is what it is, and matching the shape "
                   "directly does not add any."},
    "gauge_table": {k: v["gauge"] for k, v in g["arms"].items()},
    "summed_gauge": {k: v["sum"] for k, v in g["arms"].items()},
    "delivered": {"before": "v17_jpsi_only", "after": "v26_meanlim",
                  "why": "v17's W1 gauge is 2.04, i.e. its mass distribution is twice "
                         "as far from the data as applying no correction at all. v26 "
                         "fixes both borrowed defects and is best on the summed gauge."},
    "cost": {"closure_10pct": {"v17": 28, "v26": 21},
             "median_ratio": {"v17": 0.976, "v26": 0.999},
             "note": "v26 is unbiased in the centre and more scattered; the fixed 10% "
                     "band penalises scatter, and the paper already argues the band is "
                     "not a measurement."},
}
(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/borrowed_fixes.json").write_text(json.dumps(rep, indent=1),
                                                     encoding="utf-8")
print("borrowed_fixes.json written")
print(f"  v26 summed gauge {g['arms']['v26 cap + mean limits']['sum']:.3f} "
      f"(v17 {g['arms']['v17 delivered']['sum']:.3f})")
print(f"  tail {mp['arms']['v17 delivered']['beyond_150MeV_pct']:.2f}% -> "
      f"{mp['arms']['v26 cap + mean limits']['beyond_150MeV_pct']:.2f}%")
