import json, pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/rochester_baseline.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["comparison_with_neural_model"] = {
 "rochester_family": {"in_sample_jpsi": d["regions"]["jpsi"],
                      "out_of_sample_n_pass": d["out_of_sample"]["n_pass"],
                      "out_of_sample_n_bins": d["out_of_sample"]["n_bins"],
                      "out_of_sample_fraction": d["out_of_sample"]["fraction"]},
 "neural_v7": {"in_sample_jpsi": "11/12 (loss/bin 0.00023)",
               "out_of_sample_n_pass": 18, "out_of_sample_n_bins": 24,
               "out_of_sample_fraction": 0.75},
 "verdict": ("the neural response beats the analytic family on the extrapolation "
             "(18/24 = 75% vs 14/21 = 67%) and on the in-sample fit "
             "(loss/bin 0.00023 vs 0.0253, a factor ~110). The margin is largest "
             "on Upsilon(1S): median ratio 1.004 (neural) vs 1.050 (analytic).")
}
d["the_baseline_reproduced_the_identifiability_degeneracy"] = {
 "observation": ("the fit drove sigma_phi to 2.2e-5 rad (0.022 mrad) while "
                 "sigma_eta stayed at 0.305 mrad, i.e. it switched the angular "
                 "smearing off in phi and inflated the momentum term to compensate"),
 "why_this_matters": ("this is the same trade-off that identifiability_test.json "
                      "found independently: a factor-2 change in per-muon momentum "
                      "error reproduces the same mass width to 0.87% when the "
                      "angular error moves the other way. The analytic family, free "
                      "to choose, runs straight into that direction."),
 "status": "independent corroboration of the Section 2.6 result"
}
d["caveats"] = [
 "the bin counts differ: the analytic baseline had 21 out-of-sample bins available, "
 "the neural closure reported 24. The percentages are therefore not exactly "
 "like-for-like and both counts are quoted.",
 "the family has 5 free parameters against the network's 20,559, so this measures "
 "'the functional form is too rigid', not 'neural always wins'.",
 "a published Rochester tune was not used -- the parameters were fitted to our own "
 "anchors, which is the harder and more honest comparison for the baseline, but it "
 "is not the official CMS calibration."
]
p.write_text(json.dumps(d, indent=1), encoding="utf-8")
print("rochester_baseline.json updated")
