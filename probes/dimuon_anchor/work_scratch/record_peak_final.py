"""Final verdict on the peak shape: a real ~7% distortion, not a gross skew.

Four wrong turns were needed to get here, and each one exaggerated the problem:

  subtracted data vs signal sim     core/data 0.86, high/data 3.55  <- inflated
  K = 1 instead of K = 3            core/data 0.90, high/data 2.58  <- did not help
  clip at 2 sigma                   core/data 0.96 on the deleted sample only
  background ADDED to the sim       core/data 0.93, high/data 1.19  <- the honest one

The construction that is not biased either way is to leave both distributions intact:
expected = N_signal * sim + background(m), compared against the raw data.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sb = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/shape_with_background.json").read_text(encoding="utf-8"))
gz = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/residual_gaussianity.json").read_text(encoding="utf-8"))

rep = {
    "honest_numbers": sb,
    "verdict": {
        "core_ratio": sb["arms"]["K=3 f_tail 0.06 (delivered)"]["core"] / sb["raw_data"]["core"],
        "high_ratio": sb["arms"]["K=3 f_tail 0.06 (delivered)"]["high"] / sb["raw_data"]["high"],
        "low_ratio": sb["arms"]["K=3 f_tail 0.06 (delivered)"]["low"] / sb["raw_data"]["low"],
    },
    "what_was_wrong_in_the_alarming_version": (
        "comparing sideband-subtracted data against a signal-only simulation. The "
        "subtraction removes the data's own tails, so the controlled distribution looks "
        "narrower than it is and the simulation looks tail-heavy. The same mistake was "
        "made earlier on the core width (26.7 MeV appeared against the simulator's 34.5)."),
    "what_the_mixture_is_not_responsible_for": (
        "K = 1 gives core/data 0.94 and high/data 1.17 against K = 3's 0.93 and 1.19, so "
        "the two-component mixture is not the cause of the remaining distortion."),
    "the_remaining_cause": {
        "evidence": {"skew_at_eta_2": gz["points"]["pt12.0_eta2.0_q-1.0"]["skew"],
                     "kurtosis_at_eta_2": gz["worst_kurtosis"]},
        "reading": ("the residual at |eta| ~ 2 is right-skewed, so the response pushes a "
                    "few muons to higher momentum there. Two such muons give a high-mass "
                    "tail the data does not have, which is the +19% on the high side.")},
    "fix": {
        "cheapest_that_works": ("constrain the mean residual at high |eta| during "
                               "training: the anchors there are sparse, so the fit buys "
                               "width with a one-sided tail instead of matching the "
                               "central value"),
        "not_a_fix": "raising or lowering f_tail: the core ratio is 0.86-0.91 for every trained value",
        "also_not_a_fix": "switching to a single Gaussian: measured, 0.94 against 0.93",
        "acceptable_stopgap": ("discard pairs whose reco mass is more than 50 MeV from the "
                               "resonance, which removes the high-side tail at the cost "
                               "of 20% of the sample")},
    "for_the_figure": (
        "the figure should either show the raw data with the background added to the "
        "simulation, or state in the caption that the data curve is sideband-subtracted "
        "and that subtraction suppresses its tails. As drawn, the reader attributes the "
        "background removal to the model."),
}
(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/peak_shape_final.json").write_text(json.dumps(rep, indent=1),
                                                       encoding="utf-8")
v = rep["verdict"]
print(f"core/data {v['core_ratio']:.2f}  high/data {v['high_ratio']:.2f}  "
      f"low/data {v['low_ratio']:.2f}")
print("wrote results/ml/peak_shape_final.json")
