"""Does the response preserve the pair mass on real J/psi pairs?

A single rebuilt J/psi pair came back at 2.939 GeV against a truth of 3.097 -- a 158 MeV
shift, five times the resolution. If that were typical the closure would have seen it, so
either that pair is atypical or there is a systematic the closure's width-only test
cannot see. This measures the reco-minus-truth mass distribution on 20k real pairs.
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, "code")
from ml.fastsim import FastSimulator  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES, rebuild_at_mass_4vec  # noqa: E402

M0 = RESONANCES["jpsi"].mass
d = load_window(M0 - 0.15, M0 + 0.15, cap=60_000)
i = np.arange(min(20_000, d["m"].size))
t1, t2 = rebuild_at_mass_4vec(d["pt1"][i], d["eta1"][i], d["phi1"][i],
                              d["pt2"][i], d["eta2"][i], d["phi2"][i], M0)
truth = np.sqrt(np.clip(d["m"][i] * 0 + M0 ** 2, 1e-9, None))  # exactly M0 by construction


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
print(f"{i.size:,} real J/psi pairs, truth mass fixed at {M0:.5f} GeV")
print(f"  reco mass shift: median {np.median(dm)*1000:+.2f} MeV   "
      f"68% [{np.percentile(dm,16)*1000:+.2f}, {np.percentile(dm,84)*1000:+.2f}] MeV")
print(f"  mean {dm.mean()*1000:+.2f} MeV   sd {dm.std()*1000:.2f} MeV")
print(f"  fraction within +-50 MeV: {np.mean(np.abs(dm) < 0.05)*100:.1f}%")
print(f"  fraction within +-150 MeV: {np.mean(np.abs(dm) < 0.15)*100:.1f}%")
worst = np.argsort(-np.abs(dm))[:5]
print("  the five worst pairs:")
for j in worst:
    print(f"    truth pt {np.hypot(np.asarray(t1['px'])[j], np.asarray(t1['py'])[j]):6.1f} "
          f"{np.hypot(np.asarray(t2['px'])[j], np.asarray(t2['py'])[j]):6.1f}  "
          f"shift {dm[j]*1000:+8.2f} MeV")
