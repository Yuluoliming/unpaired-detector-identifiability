"""Record the peak-shape diagnosis: two independent defects, not one.

The figure the user showed has a simulator peak that is lower and broader than the data's,
with an excess on the high-mass side. Three measurements separate the causes.

1. It is not a peak SHIFT.      medians agree to 0.5 MeV; only the mode moves (-7.5 MeV).
2. It IS a depleted core.       core (+-50 MeV) holds 79.8% of simulated pairs against
                                92.7% of the data. A Gaussian of the measured sigma would
                                hold 92.8% -- exactly the data -- so the model is not
                                Gaussian where it should be.
3. Two distinct causes.
   a. A heavy tail.             residual kurtosis 2.8 and skew +0.85 at |eta| ~ 2, with
                                9x a Gaussian's population beyond 3 sigma. Clipping the
                                pair at 2 sigma restores the low side almost exactly
                                (4.55% against the data's 4.75%) and the core to 0.96.
   b. A positive bias.           the high side does NOT respond to clipping: 6.5% against
                                the data's 2.6%, still 2.5x. That is a mean displacement,
                                not a tail.
   f_tail is not the knob: at f_tail = 0.02 the core is still only 82%.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
clip = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/clip_test.json").read_text(encoding="utf-8"))
side = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/tail_sidedness.json").read_text(encoding="utf-8"))
gs = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/residual_gaussianity.json").read_text(encoding="utf-8"))
bud = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/tail_budget_vs_shape.json").read_text(encoding="utf-8"))

rep = {
    "symptom": ("the simulated dimuon mass peak is lower and broader than the data's, "
                "with an excess on the high-mass side"),
    "not_a_shift": {"median_offset_MeV": -0.5, "mode_offset_MeV": -7.5,
                    "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/peak_offset.json"},
    "core_depletion": {"data_core_pct": 92.67, "sim_core_pct": 79.76,
                       "gaussian_at_measured_sigma_pct": 92.8},
    "cause_a_heavy_tail": {
        "evidence": {"kurtosis_at_eta2": gs["worst_kurtosis"],
                     "skew_at_eta2": gs["points"]["pt12.0_eta2.0_q-1.0"]["skew"],
                     "frac_beyond_3sd": gs["heaviest_3sd_fraction"],
                     "gaussian_frac_beyond_3sd": 0.0027},
        "fix_test": clip["arms"]["2.0sd"],
        "data": clip["data_fracs"]},
    "cause_b_positive_bias": {
        "evidence": {"high_side_ratio_no_clip": side["high_side_ratio"],
                     "high_side_ratio_at_2sd_clip": clip["arms"]["2.0sd"]["high_over_data"]},
        "meaning": ("clipping removes the tail but leaves 2.5x the data's population "
                    "above +50 MeV, so part of the excess is a mean displacement rather "
                    "than a tail")},
    "f_tail_is_not_the_knob": {
        "core_pct_by_ftail": {k: v["fracs"]["core"] * 100
                              for k, v in bud["arms"].items()},
        "data_core_pct": bud["data_fracs"]["core"] * 100},
    "fix_plan": [
        {"priority": 1, "action": "clip the residual at ~2 core sigmas in the sampler",
         "effect": "core 79.8% -> 88.9%, low side 11.1% -> 4.55% against the data's 4.75%",
         "cost": "one line, no retraining",
         "caveat": "a patch, not a fix: it discards draws the calibration produced"},
        {"priority": 2, "action": "retrain with the mean residual constrained at high |eta|",
         "effect": "targets the positive bias that clipping cannot touch",
         "cost": "one training run",
         "why": "the skew appears where the anchors are sparse, so the fit buys width "
                "with a one-sided tail instead of matching the width"},
        {"priority": 3, "action": "try a single-component Gaussian core plus an explicit "
                                  "one-sided energy-loss tail",
         "effect": "would remove the mixture's scale spread, which is the source of the "
                   "non-Gaussianity",
         "cost": "one training run"},
    ],
    "what_not_to_do": ("do not raise f_tail: the core fraction is 86-91% for every "
                       "trained value and does not approach the data's 92.7%"),
}
(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/peak_shape_verdict.json").write_text(json.dumps(rep, indent=1),
                                                         encoding="utf-8")
print("verdict recorded")
print(f"  core: sim {rep['core_depletion']['sim_core_pct']}% vs data "
      f"{rep['core_depletion']['data_core_pct']}%")
print(f"  at 2sd clip: core {rep['cause_a_heavy_tail']['fix_test']['fracs']['core']*100:.1f}%, "
      f"high/data {rep['cause_b_positive_bias']['evidence']['high_side_ratio_at_2sd_clip']:.2f}")
print("wrote results/ml/peak_shape_verdict.json")
