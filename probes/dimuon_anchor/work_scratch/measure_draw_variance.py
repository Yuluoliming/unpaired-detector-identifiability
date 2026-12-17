"""How much does one draw of the simulator vary?

The model is a mixture: each event's residual is drawn from one of K components chosen
at random. Two calls with different seeds therefore give slightly different batches, and
the core width has a sampling variance that a deliverable must quote rather than hide.
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, "code")
from ml.fastsim import FastSimulator  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES, rebuild_at_mass_4vec  # noqa: E402

M0 = RESONANCES["jpsi"].mass
d = load_window(M0 - 0.15, M0 + 0.15, cap=150_000)
i = np.flatnonzero(d["event_id"].astype(np.int64) % 2 == 0)
t1, t2 = rebuild_at_mass_4vec(d["pt1"][i], d["eta1"][i], d["phi1"][i],
                              d["pt2"][i], d["eta2"][i], d["phi2"][i], M0)


def cw(x):
    return float((np.percentile(x, 84) - np.percentile(x, 16)) / 2)


widths = []
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for seed in range(8):
        fs = FastSimulator(seed=seed)
        rec = fs.pair(d["pt1"][i], d["eta1"][i], d["phi1"][i], d["q1"][i],
                      d["pt2"][i], d["eta2"][i], d["phi2"][i], d["q2"][i])
        sel = np.abs(rec["m"] - M0) < 0.05
        widths.append(cw(rec["m"][sel]))

print("sim core width over 8 seeds (MeV):", [round(w * 1000, 2) for w in widths])
print(f"  mean {np.mean(widths)*1000:.2f}  sd {np.std(widths, ddof=1)*1000:.2f}  "
      f"range {min(widths)*1000:.2f}-{max(widths)*1000:.2f}")
