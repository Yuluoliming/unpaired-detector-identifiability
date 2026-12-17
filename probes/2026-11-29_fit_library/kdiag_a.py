# -*- coding: utf-8 -*-
import os
import sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, "probes", "2026-11-29_background_layer"), os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"), os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")
import bg_layer as BL
import kbackend as KB
stride = 1000
z, j, wj = BL.pools()
res = "Z"
idx = np.arange(0, z["n"], stride)
def mom(theta):
    sums, _ = KB.model_cell_sums(res, z, j, wj, theta, 1, stride, idx=idx)
    return {int(c): (d["n_win"], d["sum_m"] / d["n_win"],
                     d["sum_m2"] / d["n_win"] - (d["sum_m"] / d["n_win"]) ** 2) for c, d in sums.items()}
thetas = {"0": 0.0, "+2e-5": 2e-5, "-2e-5": -2e-5, "+2e-4": 2e-4}
out = {}
for name, a in thetas.items():
    t = np.zeros(12); t[0] = a
    out[name] = mom(t)
for c in sorted(out["0"]):
    n0, m0, v0 = out["0"][c]
    print("cell %2d n %5d | mean: 0 %8.4f +2e-5 %8.4f +2e-4 %8.4f | deriv@2e-5 %.2f  secant %.2f"
          % (c, n0, m0, out["+2e-5"][c][1], out["+2e-4"][c][1],
             (out["+2e-5"][c][1] - out["-2e-5"][c][1]) / 4e-5, (out["+2e-4"][c][1] - m0) / 2e-4))
    print("        var : 0 %8.4f +2e-5 %8.4f +2e-4 %8.4f | deriv@2e-5 %.2f  secant %.2f"
          % (v0, out["+2e-5"][c][2], out["+2e-4"][c][2],
             (out["+2e-5"][c][2] - out["-2e-5"][c][2]) / 4e-5, (out["+2e-4"][c][2] - v0) / 2e-4))
