import json, pathlib
out = {
 "loop": "step-by-step feasibility of extensions A, B, C",
 "A_full_shape_poisson": {
   "status": "trainable, but NOT yet demonstrated informative",
   "what_works": {
     "hard_histogram": "loss.requires_grad = False, gradient 0 -> cannot train",
     "soft_histogram": "requires_grad True; |grad| = 1.41e7 (jpsi), 1.17e5 (Z)",
     "cost": "51-112 ms per region per forward+backward at 20k events",
     "broad_prior": "the Z no longer produces an unsatisfiable floor"
   },
   "what_fails": {
     "scan_of_a_resolution_multiplier_k": {
       "jpsi": "minimum at k=0.6 (scan boundary), monotone decreasing",
       "z": "minimum at k=0.6 (scan boundary), NLL spread only 0.008%"
     },
     "diagnosed_cause": ("the comparison is not like-for-like: the sideband-subtracted "
                         "data residual has core sigma 24.8 MeV while the anchor fit "
                         "gives 31.2 MeV (over-subtraction), and the template mixes all "
                         "(eta,pT) slices giving 36.3 MeV. ratio 1.46 ~ 1/0.6, which is "
                         "exactly the k the scan prefers.")
   },
   "verdict": ("A is technically feasible but the informative version needs a per-"
               "(eta,pT)-bin simultaneous signal+background fit, not an inclusive "
               "subtract-then-compare. Until that exists, A is UNPROVEN, not failed."),
   "second_limitation": ("Even a perfect mass-shape likelihood cannot separate momentum "
                         "from angular resolution: identifiability_test.json shows a "
                         "factor-2 degeneracy at 0.87% mass agreement. A can fix the "
                         "broad-prior floor; it cannot fix identifiability.")
 },
 "B_explicit_pT_basis": {
   "premise_tested": "does the data contain the curvature term b in sigma/m = a (+) b*pT?",
   "measured": {"pair_pt_GeV": [4.2, 6.5, 11.5, 27.5],
                "sigma_over_m_pct": [0.843, 0.549, 0.324, 0.144]},
   "fit": {"a_pct": 0.651, "b_per_GeV": 0.0},
   "verdict": ("REFUTED as a data-driven improvement. The anchor data are described by "
               "a pure 1/pT fall over 4-28 GeV; the curvature coefficient fits to zero. "
               "An explicit a (+) b*pT head would therefore inject an EXTERNAL prior on b "
               "rather than measure it. That is legitimate only if declared as an "
               "external assumption (e.g. from CMS performance papers), not as a result."),
   "correction_to_earlier_claim": ("I previously described the anchors as sitting in a "
                                   "flat 'valley' of the resolution curve. That is true "
                                   "for the ABSOLUTE width (35.8 -> 39.6 MeV) but the "
                                   "RELATIVE width falls steeply, 0.84% -> 0.14%, i.e. "
                                   "1/pT behaviour. The anchors sit on the falling branch, "
                                   "so extrapolating that trend to 100 GeV would go DOWN "
                                   "while the physics turns UP.")
 },
 "C_per_region_normalisation": {
   "premise_tested": "do the 3 Z bins dominate the loss, making normalisation the fix?",
   "measured_from_fit_report_v8b": {"jpsi_sum_loss": 0.00311, "jpsi_bins": 12,
                                    "z_sum_loss": 0.00028, "z_bins": 3,
                                    "Z_share_of_total_loss_pct": 8.2},
   "verdict": ("PREMISE REFUTED. I earlier claimed the Z bins carry far more loss than "
               "all J/psi bins combined; the fit report says the Z carries only 8.2%. "
               "Per-region normalisation (extension C) would therefore NOT fix the "
               "degradation. The damage must come from the coupling through the shared "
               "trunk, which normalisation does not touch."),
   "self_correction": "the earlier 'weight imbalance' explanation was wrong and is withdrawn"
 },
 "net_priority_after_the_tests": {
   "A": "worth building, but the honest version is a per-bin simultaneous fit -- a real "
        "piece of work, not a tweak. And it cannot beat the identifiability limit.",
   "B": "does not add information from this data; only an external curvature prior would",
   "C": "not the fix; the coupling through the shared trunk is"
 }
}
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/extABC_feasibility.json")
p.write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote", p)
