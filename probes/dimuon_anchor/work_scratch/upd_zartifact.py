import json, pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_scale_anchor_test.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["second_attempt_prior_truth"] = {
  "ckpt": "neural_response_v8c_zprior.pt",
  "setup": "Z truth taken from the MG5+Pythia generator prior (which DOES contain FSR) "
           "instead of boosting observed pairs to the PDG mass",
  "result": {"pass": 19, "n": 36,
             "jpsi": [7, 16, 1.106], "psi2s": [6, 10, 1.095], "ups1s": [6, 10, 1.081]},
  "comment": "worse than the data-truth attempt (27/36) and much worse than no Z at all (29/36)"
}
d["both_attempts"] = {
  "no_z_v7": {"pass": 29, "medians": [1.023, 1.009, 1.004]},
  "z_data_truth": {"pass": 27, "medians": [1.062, 1.040, 1.032]},
  "z_prior_truth": {"pass": 19, "medians": [1.106, 1.095, 1.081]},
}
d["why_the_Z_term_dominates"] = {
  "mechanism": ("The loss adds W_MU*(mu_sim - mu_meas)^2/sigma^2 per bin. For the Z the "
                "FSR-induced peak offset is ~380 MeV against sigma ~800-1200 MeV, so "
                "dm^2 ~ 0.1 per bin; the J/psi bins are already converged to ~2e-4 per "
                "bin. Three Z bins therefore carry far more loss than the twelve "
                "J/psi bins and pull the shared momentum scale."),
  "evidence": "final loss 0.00281 (12 bins, no Z) -> 0.00339 (15 bins, Z data truth) "
              "-> 0.00473 (15 bins, Z prior truth)",
  "caveat": "this is a diagnosis of the weight balance, not a proven mechanism"
}
d["verdict"] = ("The Z carries real scale information, but in this pipeline every way "
                "we have wired it in makes the closure worse (29 -> 27 -> 19 of 36). "
                "Using it requires (a) an explicit FSR-corrected reference rather than "
                "the raw observed peak, (b) an explicit weight that keeps the Z term "
                "from dominating, and (c) a truth sample that populates the Z's high-pT "
                "cell. None of the three is in place, so the delivered model stays "
                "J/psi-only.")
p.write_text(json.dumps(d, indent=1), encoding="utf-8")
print("artifact updated with both attempts and the diagnosis")
