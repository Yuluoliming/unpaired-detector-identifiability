import json, pathlib
out = {
 "limitation": "#6 the tail is not learned from data",
 "the_measurement_exists_but_is_unusable": {
   "definition": "tail_frac_3sig = (background-subtracted yield beyond 3 sigma) / (yield inside 3 sigma)",
   "null_pure_gaussian_pct": 0.271,
   "model_f002_pct": 0.357, "model_f006_pct": 0.530,
   "measured": {"jpsi": {"value_pct": -0.710, "noise_pct": 0.342, "significance": -2.08},
                "psi2s": {"value_pct": -0.600, "noise_pct": 1.542},
                "ups1s": {"value_pct": 0.000, "noise_pct": 0.569},
                "ups2s": {"value_pct": -0.174, "noise_pct": 1.745},
                "z": {"value_pct": 52.335, "noise_pct": 0.026,
                      "note": "this is the Breit-Wigner plus FSR, not a detector tail"}},
   "why_unusable": ("the ratio subtracts the fitted background from the counts OUTSIDE "
                    "3 sigma, where the signal is small and the background large; the "
                    "Poisson error of that background meets or exceeds the signal. For "
                    "J/psi the result is itself 2.1 sigma from zero, and in the "
                    "direction a background over-subtraction would bias it -- the same "
                    "bias that made the residual core 24.8 MeV against the anchor's "
                    "31.2 MeV.")
 },
 "but_the_tail_is_required": {
   "arm_ftail_0.00": {"closure": "23/36", "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v9_ftail00/hist_validation.json",
                      "catastrophic_outlier": "|eta| 1.8-2.4, mu pT 8-15: ratio 0.248 "
                                             "(four times too narrow)"},
   "arm_ftail_0.02": {"closure": "24/36"},
   "arm_ftail_0.06": {"closure": "29/36 at the 400k cap, 30/36 at the 16M cap",
                      "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v7.pt"},
   "interpretation": ("without the wide component the model cannot reproduce the widest "
                      "slices and in one case collapses to a quarter of the width. The "
                      "6% ladder component mostly lands INSIDE 3 sigma (a 1.5x component "
                      "puts only 4.5% of its own events beyond 3 sigma of the core), so it "
                      "acts as an effective core widening rather than a far tail.")
 },
 "verdict": {
   "status": "CHARACTERISED, not solved -- and it cannot be solved from this observable",
   "statement": ("the detector tail is a necessary part of the response that the "
                 "resonance line shape cannot calibrate. Removing it costs 6-7 slices "
                 "of closure; measuring it from the line shape is noise- and "
                 "bias-dominated. It must therefore be declared as a systematic, which "
                 "this work already does (tail-sensitivity: sigma_m +/- 5.5%, i.e. 55% "
                 "of the 10% tolerance)."),
   "what_would_calibrate_it": ["a track-level resolution study rather than a resonance fit",
                               "the pT dependence of the core width, which the tail enters "
                               "differently from sigma_core",
                               "an external CMS performance constraint, declared as such"],
   "honest_limitation_text": ("the tail fraction is a hyperparameter in tension with the "
                              "line-shape measurement at the few-sigma level. It is kept "
                              "because the closure requires it, and its effect on every "
                              "quoted number is bounded by the measured sensitivity "
                              "(+/-5.5% on sigma_m).")
 }
}
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/tail_limitation_verdict.json")
p.write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote", p)
