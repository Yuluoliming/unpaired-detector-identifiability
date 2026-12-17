import json, pathlib
st = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_statistics.json").read_text(encoding="utf-8"))
cl = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_with_statistics.json").read_text(encoding="utf-8"))
vol = {
 "jpsi":  {"pairs_in_window": 6760474, "slices": 20, "usable": 19, "median_peak_yield": 91859},
 "psi2s": {"pairs_in_window": 1125691, "slices": 18, "usable": 11, "median_peak_yield": 3965},
 "ups1s": {"pairs_in_window": 1050268, "slices": 16, "usable": 10, "median_peak_yield": 8559},
 "ups2s": {"pairs_in_window": 357791,  "slices": 15, "usable": 2,  "median_peak_yield": 37},
 "z":     {"pairs_in_window": 6931519, "slices": 10, "usable": 3,  "median_peak_yield": 1815582},
}
out = {
 "question": "is the data volume enough to make the statistical uncertainty small?",
 "data_volumes": {
   "cms_total_os_pairs": 74624201,
   "cms_pairs_inside_the_five_anchor_windows": 16225743,
   "per_region": vol,
   "generated_prior_pairs": {"jpsi": 300000, "psi2s": 270805, "ups1s": 17262,
                             "ups2s": 4888, "z": 87655, "dy_continuum": 107194}
 },
 "statistical_error_on_the_anchor_width": {
   r: {"median_pct": st["per_region_statistics"][r]["median_rel_sigma_err"]*100,
       "worst_pct": st["per_region_statistics"][r]["worst_rel_sigma_err"]*100}
   for r in st["per_region_statistics"]},
 "statistical_vs_model_error": {
   r: {"median_stat_pct": cl["regions"][r]["median_rel_err_meas"]*100,
       "median_model_pct": cl["regions"][r]["median_abs_log_ratio"]*100,
       "stat_over_model": cl["regions"][r]["stat_over_model"]}
   for r in cl["regions"]},
 "verdict": {
   "jpsi": "statistics NOT limiting -- 0.29% against a 4.7% model spread (ratio 0.06). "
           "The 10% band is a genuine test of the model here.",
   "psi2s": "BORDERLINE -- 2.36% against 3.13% (ratio 0.76). The anchor uncertainty is "
            "76% of the model spread, so the two cannot be separated any more.",
   "ups1s": "SIGNIFICANT -- 3.70% against 5.54% (ratio 0.67). Two thirds of the observed "
            "spread is compatible with the anchors' own statistical noise.",
   "ups2s": "UNUSABLE -- 13.98% and only 2 usable slices out of 15.",
   "z": "1.93% but only 3 usable slices, and the width criterion blocks it anyway"
 },
 "does_relaxing_the_criterion_help": {
   "criterion": "|log(sigma_sim/sigma_meas)| <= max(10%, 2 * anchor statistical error)",
   "fixed_10pct": "29/36", "two_sigma": "29/36", "rescued": 0,
   "meaning": "no failure is a statistical fluke: every slice that fails the 10% band "
              "also fails a 2-sigma compatibility test. The failures are model errors."
 },
 "what_this_caps": {
   "statement": "the achievable closure precision on Upsilon(1S) is floored at about "
                "3.7% by the anchors themselves, independent of the model",
   "can_we_improve_it": "no, not with this dataset: reaching 0.2% would need about "
                        "(3.7/0.2)^2 = 342 times more events in those slices, and the "
                        "analysis already uses the entire Run2012 open-data sample",
   "consequence": "the 10% band is appropriate for J/psi (0.3% anchor error) and only "
                  "marginal for Upsilon (3.7%). Reporting the Upsilon result as a "
                  "10%-band pass count without quoting the anchor precision overstates "
                  "how sharp that test is."
 }
}
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/data_volume_and_statistics.json")
p.write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote", p)
