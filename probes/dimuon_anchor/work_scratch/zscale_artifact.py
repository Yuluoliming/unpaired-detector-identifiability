import json, pathlib
out = {
 "question": "Can the resonance mass peak constrain the per-muon response? "
             "And can the Z be used in training as originally designed?",
 "answer_1": "Yes, but only in the mass direction (see identifiability_test.json).",
 "answer_2": ("The Z can be wired in only as a PEAK-POSITION anchor, and doing so "
              "makes the closure worse, because the Z peak carries a -0.42% QED "
              "final-state-radiation shift that biases the shared momentum scale."),
 "why_z_had_zero_bins_before": {
   "step1": "10 Z anchor slices, only 3 marked usable (the rest fail mu_pdg_ok "
            "because the peak is FSR-shifted away from the PDG mass)",
   "step2": "of those 3, all fail the shape ladder: fracs[1] = 0.232 / 0.292 / 0.330 "
            "against a required > 0.45, because sideband subtraction leaves a broad "
            "pedestal (the stream has no isolation)",
   "step3": "load_shape_targets() therefore returned 0 Z bins",
   "step4": "the loss silently skipped the region; the pipeline kept advertising "
            "a J/psi + Z training set. NOW FIXED: a requested region with zero "
            "bins raises instead of being skipped."
 },
 "controlled_comparison": {
   "v7_jpsi_only":   {"shape_bins": 12, "position_bins": 0, "pass": 29, "n": 36,
                      "jpsi": [13, 16, 1.023], "psi2s": [9, 10, 1.009],
                      "ups1s": [7, 10, 1.004],
                      "ckpt": "neural_response_v7.pt"},
   "v8b_jpsi_plus_z":{"shape_bins": 12, "position_bins": 3, "pass": 27, "n": 36,
                      "jpsi": [13, 16, 1.062], "psi2s": [7, 10, 1.040],
                      "ups1s": [7, 10, 1.032],
                      "ckpt": "neural_response_v8b_jpsiz900.pt"},
   "hyperparameters_identical": {"steps": 900, "n_pairs": 200000,
                                 "sig_hi_a": 0.06, "ftail": 0.06, "w_mu": 1.0}
 },
 "z_position_bins_are_satisfied": {
   "z_ieta0": {"mu_sim": 90.9867, "mu_data": 90.9821, "diff_MeV": 4.6},
   "z_ieta1": {"mu_sim": 90.9791, "mu_data": 90.9875, "diff_MeV": 8.4},
   "z_ieta2": {"mu_sim": 90.9212, "mu_data": 90.9196, "diff_MeV": 1.6},
   "comment": "the Z bins ARE fitted well; the damage is to the low-mass scale"
 },
 "verdict": "The Z cannot serve as a scale anchor as-is. It would first need an "
            "explicit FSR model, which this work does not have. v7 (J/psi only) "
            "remains the delivered model, and the training set must be stated "
            "as J/psi only.",
}
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_scale_anchor_test.json")
p.write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote", p)
