"""Record the definitive gauge measurement and what it says about optimisation.

Three attempts at the gauge taught three things:

1. raw data vs signal-only simulator inflates the data's width (background);
2. sideband subtraction removes the signal's own tail too, which deflates it and makes
   the simulator look 29% too wide;
3. in a narrow window where neither problem exists, the two disagree by nothing.

    window   core(data)  core(sim)   KS     W1     width
    +/-0.03     18.4       18.7     0.071  0.102   0.008
    +/-0.05     26.7       26.8     0.079  0.107   0.000
    +/-0.08     34.6       31.3     0.073  0.140   0.091
    +/-0.15     45.5       32.0     0.165  0.370   0.293

The model is at the floor in the core. The degradation with window width is the tail,
and the tail cannot be optimised because the data's own tail composition -- signal tail
plus combinatoric background -- is not separable without a background model.

Conclusion: there is no optimisation space left in the core, and the residual is a
measurement limitation rather than a model one.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
n = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_narrow_window.json").read_text(encoding="utf-8"))

rep = {
    "windows": n["windows"],
    "attempts_and_what_they_taught": [
        {"attempt": "raw data vs signal-only sim",
         "flaw": "the data carries a combinatoric background; its IQR is 45.6 MeV "
                 "against the simulator's 34.5, and the W1 gauge reaches 2.05"},
        {"attempt": "sideband-subtracted data",
         "flaw": "subtraction removes the signal's own tail as well; the data IQR falls "
                 "to 26.7 MeV and the simulator then looks 29% too wide (W1 gauge 3.57)"},
        {"attempt": "narrow window, no subtraction",
         "flaw": "none for the core; valid only where the background is small"},
    ],
    "the_control_that_matters": {
        "window_pm_0.05": n["windows"]["0.05"],
        "reading": ("core width 26.7 against 26.8 MeV and a width gauge of 0.000: the "
                    "simulator is at the noise floor in the core."),
    },
    "optimisation_verdict": (
        "the core has no optimisation space left. The tail is the only gap and it is not "
        "optimisable from this data, because the measured tail mixes the signal's own "
        "radiation with combinatoric background and the two cannot be separated without "
        "a background model this analysis does not have."),
    "consequence_for_the_paper": (
        "the three-metric gauge table computed on raw or subtracted data must be replaced "
        "by the window-dependent one, and the W1 gauge of 3.57 must be withdrawn."),
}
(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_verdict.json").write_text(json.dumps(rep, indent=1),
                                                    encoding="utf-8")
print("recorded. window +/-0.05: width gauge",
      round(n["windows"]["0.05"]["gauge"]["w"], 4),
      " W1 gauge", round(n["windows"]["0.05"]["gauge"]["w1"], 3))
print("wrote results/ml/gauge_verdict.json")
