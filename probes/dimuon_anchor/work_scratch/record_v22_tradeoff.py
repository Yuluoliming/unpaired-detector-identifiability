"""The v22 trade-off: better global peak shape, worse per-cell calibration.

    model   closure   global FWHM vs data
    v17     28/36     +27.8%
    v22     21/36     +11.1%

The tight angular cap removes the unphysical angular smearing, which flattens the global
mass shape towards the data. But it also removes headroom the fit was using to match the
per-cell widths, so seven slices stop passing.

Neither model dominates, and switching on the visible figure alone would be optimising for
the plot. The paper's own thesis says the closure cannot arbitrate between models, so
this records the trade-off rather than resolving it by preference.
"""
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def ratios(path):
    d = json.loads((ROOT / path).read_text(encoding="utf-8"))
    out = {}
    for reg in ("jpsi", "psi2s", "ups1s"):
        for r in d["regions"].get(reg, {}).get("rows", []):
            out[(reg, r["ieta"], r["ipt"])] = r["ratio"]
    return out


v17 = ratios("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v17_jpsi_only/hist_validation.json")
v22 = ratios("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v22_tight/hist_validation.json")
shape = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/core_shape_compare.json").read_text(encoding="utf-8"))

common = sorted(set(v17) & set(v22))
a = np.array([v17[k] for k in common])
b = np.array([v22[k] for k in common])

rep = {
    "cells": len(common),
    "closure_10pct": {"v17": int(np.sum(np.abs(a - 1) <= 0.10)),
                      "v22": int(np.sum(np.abs(b - 1) <= 0.10))},
    "median_ratio": {"v17": float(np.median(a)), "v22": float(np.median(b))},
    "mean_abs_log": {"v17": float(np.mean(np.abs(np.log(a)))),
                     "v22": float(np.mean(np.abs(np.log(b))))},
    "global_peak_shape": {
        "v17": shape["arms"]["v17 delivered"],
        "v22": shape["arms"]["v22 tight angular cap"]},
    "verdict": (
        "v22 improves the global FWHM by 17 percentage points and the peak position by "
        "2.6 MeV, but loses seven closure slices. The two metrics disagree, and neither "
        "is a measurement of the response -- the closure is the calibration target, the "
        "global shape is what a user sees. Recorded, not resolved by preference."),
    "decision": (
        "v17 stays the delivered checkpoint because the calibration is what the paper "
        "claims; the peak-shape limitation is documented instead, and v22 is kept as the "
        "ablation that shows the compromise exists."),
}
(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v22_tradeoff.json").write_text(json.dumps(rep, indent=1),
                                                  encoding="utf-8")
print(f"closure {rep['closure_10pct']}  median ratio "
      f"v17 {rep['median_ratio']['v17']:.3f} v22 {rep['median_ratio']['v22']:.3f}")
print("wrote results/ml/v22_tradeoff.json")
