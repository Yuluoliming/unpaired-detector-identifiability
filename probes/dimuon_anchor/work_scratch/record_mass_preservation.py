"""Record the catastrophic tail: ~1.5% of pairs land GeV away from the truth mass.

Measuring the reco-minus-truth mass on 20,000 real J/psi pairs:

    median -5.5 MeV, 68% [-40, +34] MeV          <- the core, which is validated
    mean +32.6 MeV, sd 434 MeV                   <- driven by the tail
    80.5% within +-50 MeV, 94.7% within +-150 MeV
    worst pair +6.0 GeV

So the core is at the noise floor while roughly one pair in sixty lands hundreds of MeV
away and the worst lands six GeV away. The closure could not see this because it fits a
width, and a width is dominated by the 80% in the core. The Wasserstein metric did see
it; an earlier version of this analysis dismissed that W1 signal as a background
artefact, which was wrong.
"""
import json
import pathlib

import numpy as np
import sys

sys.path.insert(0, "code")
import warnings

from ml.fastsim import FastSimulator  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES, rebuild_at_mass_4vec  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
M0 = RESONANCES["jpsi"].mass
d = load_window(M0 - 0.15, M0 + 0.15, cap=60_000)
i = np.arange(min(20_000, d["m"].size))
t1, t2 = rebuild_at_mass_4vec(d["pt1"][i], d["eta1"][i], d["phi1"][i],
                              d["pt2"][i], d["eta2"][i], d["phi2"][i], M0)


def kin(mu):
    px = np.asarray(mu["px"], float); py = np.asarray(mu["py"], float)
    pz = np.asarray(mu["pz"], float); pt = np.hypot(px, py)
    return pt, np.arcsinh(pz / np.maximum(pt, 1e-12)), np.arctan2(py, px)


k1, k2 = kin(t1), kin(t2)
fs = FastSimulator(strict=False)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    out = fs.pair(k1[0], k1[1], k1[2], d["q1"][i], k2[0], k2[1], k2[2], d["q2"][i])
dm = out["m"] - M0

rep = {
    "n_pairs": int(i.size), "truth_mass_GeV": M0,
    "median_MeV": float(np.median(dm) * 1000),
    "p16_MeV": float(np.percentile(dm, 16) * 1000),
    "p84_MeV": float(np.percentile(dm, 84) * 1000),
    "mean_MeV": float(dm.mean() * 1000),
    "sd_MeV": float(dm.std() * 1000),
    "frac_within_50MeV": float(np.mean(np.abs(dm) < 0.05)),
    "frac_within_150MeV": float(np.mean(np.abs(dm) < 0.15)),
    "frac_beyond_150MeV": float(np.mean(np.abs(dm) > 0.15)),
    "worst_shift_GeV": float(dm[np.argmax(np.abs(dm))]),
    "why_the_closure_missed_it": (
        "the closure fits a Gaussian width per cell, and a width is set by the 80% in "
        "the core. A 1.5% tail at hundreds of MeV does not move the fitted sigma, so the "
        "closure reported agreement while the tails were wrong."),
    "how_it_was_found": (
        "the Wasserstein distance, which is linear in the displacement. An earlier "
        "reading dismissed its large gauge as a background artefact from comparing "
        "signal-only simulation to raw data; that reading was wrong, and the narrow-window "
        "test only looked at the core so it could not see the tail either."),
    "consequence": (
        "the simulator is usable for the core mass distribution and NOT usable for "
        "anything that depends on the tails: an analysis keeping 95% of events will "
        "inherit a few-percent population of pairs hundreds of MeV off."),
}
(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/mass_preservation.json").write_text(json.dumps(rep, indent=1),
                                                        encoding="utf-8")
print(f"median {rep['median_MeV']:+.1f} MeV, 68% [{rep['p16_MeV']:+.1f}, "
      f"{rep['p84_MeV']:+.1f}], beyond 150 MeV: {rep['frac_beyond_150MeV']*100:.1f}%")
print("wrote results/ml/mass_preservation.json")
