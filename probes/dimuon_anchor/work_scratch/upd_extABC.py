import json, pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/extABC_feasibility.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["A_full_shape_poisson"] = {
  "status": "FEASIBLE for the Z; NOT APPLICABLE to the quarkonia as designed",
  "step1_differentiability": {
    "hard_histogram": "loss.requires_grad = False, gradient 0 -> cannot train",
    "soft_histogram": "requires_grad True; |grad| 1.41e7 (jpsi), 1.17e5 (Z); 51-112 ms"
  },
  "step2_naive_scan": {"note": "NOT apples-to-apples",
    "jpsi": "k at scan boundary 0.6", "z": "k at boundary, spread only 0.008%"},
  "step3_diagnosis_of_step2": {
    "data_core_MeV": 24.8, "anchor_fit_MeV": 31.2, "template_core_MeV": 36.3,
    "template_over_data": 1.46,
    "comment": "1/1.46 = 0.68 ~ the k the naive scan preferred; the scan was right "
               "and the comparison was wrong (over-subtracted data, mixed-slice template)"
  },
  "step4_like_for_like": {
    "cell_coordinates": "abseta = 0.5(|eta1|+|eta2|), apt = 0.5(pt1+pt2) -- the "
                        "anchor's own definition (measure_anchor.py:203-204)",
    "background": "fitted SIMULTANEOUSLY with the signal (b0 + b1*x), not subtracted",
    "cells": {
      "jpsi_pT8_15":  {"n_prior_in_cell": 1,    "result": "impossible"},
      "jpsi_pT15_40": {"n_prior_in_cell": 0,    "result": "impossible"},
      "z_pT15_40":    {"n_data": 41230, "n_prior_in_cell": 677,
                       "k_at_min": 0.8, "interior": True},
      "z_pT40_200":   {"n_data": 517614, "n_prior_in_cell": 4023,
                       "k_at_min": 1.1, "interior": True}
    }
  },
  "verdict": {
    "z": "The full-shape likelihood IS informative: both cells give an INTERIOR "
         "minimum at k = 0.8 and 1.1, i.e. consistent with the trained model within "
         "the scan granularity. This is what the two-moment loss could never do for a "
         "prior 3.66x wider than the anchor. A works for its intended purpose.",
    "quarkonia": "A per-cell like-for-like comparison is IMPOSSIBLE with the "
                 "unweighted prior: the prior contributes 0 and 1 events to the very "
                 "cells where the data live. That is the kinematic disjointness the "
                 "acceptance reweighting works around, and it is why the data-rebuilt "
                 "truth was used for the quarkonia in the first place.",
    "caveat": "the Z cells hold only 677-4023 prior events and the NLL curves are not "
              "smooth; the minimum location is indicative, not precise"
  }
}
d["net_priority_after_the_tests"] = {
  "A": "BUILD IT for the Z only, with the per-cell simultaneous fit. It is the one "
       "extension that defeats the broad-prior floor. Do not use it for the quarkonia, "
       "where the prior is kinematically disjoint.",
  "B": "does not add information from this data (b fits to exactly 0); only an "
       "external curvature prior would, and it must be declared as such",
  "C": "not the fix (the Z carries only 8.2% of the loss); the coupling through the "
       "shared trunk is what has to change"
}
p.write_text(json.dumps(d, indent=1), encoding="utf-8")
print("extABC_feasibility.json updated with the like-for-like result")
