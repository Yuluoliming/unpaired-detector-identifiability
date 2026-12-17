# -*- coding: utf-8 -*-
"""How much of the Z variance rows' excess is the 97-101 GeV excess?  (probe; CPU, stored arrays, no pass)

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.
Why: rn_z_regions_network.py: about 2,000 pairs too many at 97-101 GeV in the cells 4 + 9, the same number with nine
response models (bare kernel, twelve parameters, the network route's fields).  At 6 to 10 GeV above the pole the
model's signal is the truth's Breit-Wigner tail, so this excess is not a property of the response.  The twelve-parameter
fit reads the width from the variance of the mass inside the frozen window 81-101 GeV, where pairs at the window's
edge weigh most.  Question: is the open Z variance row of cells 4 and 9 (fit with c = s = 0) this excess?

What is done (model zh = the fit with c = s = 0, as in rn_z_shape.py; data = the layer's cache; background = the
per-cell fit of rn_z_shape.py, read from rn_z_shape.json):
  R(a, b)     variance of (data - background) inside [a, b) over the model's, from the per-bin sums of (n, x, x^2)
  as it is    R(81, 101): the frozen window
  replaced    the same with the data's four bins 97-101 replaced by the model's (count, sum x, sum x^2 scaled by N)
  narrower    R(85, 97): a window that ends before the excess
and the excess in pairs per 1 GeV bin from 93 to 106 for cells 4 + 9.

Known answer KV1 (gates): "as it is" equals rn_z_shape.json's R of the 10 GeV window (zh) per cell to 1e-9.
Predictions, written before the run (2026-12-04; probabilities mine):
  PV1 (0.7)  cell 4: replacing the four bins takes away more than half of R(81, 101) - 1 (which is +0.0127).
  PV2 (0.6)  cell 9: the same, more than half.
  PV3 (0.5)  cells 4 + 9: the excess is spread over the four bins 97-101: no single 1 GeV bin carries more than 45 % of it.
  PV4 (0.6)  cells 4 and 9: |R(85, 97) - 1| is below 0.006 in both: inside 6 GeV of the pole the width is described.
usage: python -B rn_z_wing_in_variance.py -> rn_z_wing_in_variance.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
TP = os.path.join(os.path.dirname(HERE), "2026-12-04_twelve_parameters_under_the_rule")
MRES, NB = 91.1876, 60
CELLS = (4, 8, 9, 13, 14)


def var(n, s1, s2):
    N = n.sum()
    mu = s1.sum() / N
    return N, mu, s2.sum() / N - mu * mu


def main():
    cache = np.load(os.path.join(TP, "layer_all_cs0", "cache.npz"))
    osz, ssz = cache["os_Z"], cache["ss_Z"]
    zs = np.load(os.path.join(HERE, "rn_z_shape.npz"))
    J = json.load(open(os.path.join(HERE, "rn_z_shape.json"), encoding="utf-8"))
    zc = [int(c) for c in zs["cells"]]
    cen = 60.5 + np.arange(NB)
    xn = (cen - MRES) / 30.0
    out = {"label": "probe; the share of the 97-101 GeV excess in the Z window variance (model zh)", "cells": {}}
    worst = 0.0
    per_gev = np.zeros((2, 13))                                   # cells 4 + 9: excess and its variance, bins 93 .. 105
    for i, c in enumerate(CELLS):
        rec = J["cells"][str(c)]["zh"]
        k = rec["k0"] + rec["k1"] * xn
        d = [osz[i, j] - k * ssz[i, j] for j in range(3)]         # data minus background: n, sum x, sum x^2 per bin
        vard = osz[i, 0] + k * k * ssz[i, 0]
        h = zs["hist_zh"][zc.index(c)]
        m = [rec["N"] * h[:, j] / h[:, 0].sum() for j in range(3)]  # the model's signal per bin, scaled by the fitted N

        def R(a, b, replace=False):
            sl = slice(a - 60, b - 60)
            dd = [x[sl].copy() for x in d]
            if replace:
                r0, r1 = max(97, a) - a, min(101, b) - a
                for x, y in zip(dd, m):
                    x[r0:r1] = y[sl][r0:r1]
            N, mu, v = var(*dd)
            Nm, mum, vm = var(*[x[sl] for x in m])
            nb = np.maximum(osz[i, 0][sl], 1.0)                   # error from the counts, as rn_z_shape.py
            xb, x2b = osz[i, 1][sl] / nb, osz[i, 2][sl] / nb
            dv = (x2b - 2 * mu * xb + mu * mu - v) / N
            return float(v / vm), float(np.sqrt(np.sum(vard[sl] * dv * dv)) / vm)

        as_is, repl, narrow = R(81, 101), R(81, 101, True), R(85, 97)
        worst = max(worst, abs(as_is[0] - rec["R"][8]))
        out["cells"][str(c)] = {"R_81_101": as_is, "R_81_101_with_97_101_replaced_by_the_model": repl, "R_85_97": narrow,
                                "share_of_the_excess_removed": float((as_is[0] - repl[0]) / (as_is[0] - 1.0))}
        print("cell %2d  R(81,101) %.4f+-%.4f   with 97-101 replaced %.4f   share removed %+.2f   R(85,97) %.4f+-%.4f"
              % (c, as_is[0], as_is[1], repl[0], out["cells"][str(c)]["share_of_the_excess_removed"], narrow[0], narrow[1]))
        if c in (4, 9):
            sl = slice(33, 46)
            per_gev[0] += (d[0] - m[0])[sl]
            per_gev[1] += vard[sl]
    out["KV1"] = {"largest_difference": float(worst), "pass": bool(worst < 1e-9)}
    print("KV1", json.dumps(out["KV1"]))
    if worst >= 1e-9:
        json.dump(out, open(os.path.join(HERE, "rn_z_wing_in_variance.json"), "w", encoding="utf-8"), indent=1)
        raise SystemExit("KNOWN ANSWER FAILED: stop.")
    out["cells_4_plus_9_excess_pairs_per_bin"] = {"bin_low_edge_GeV": list(range(93, 106)), "excess": per_gev[0].tolist(), "error": np.sqrt(per_gev[1]).tolist()}
    print("cells 4 + 9, excess in pairs per 1 GeV bin, 93 .. 105: " + "  ".join("%d:%+.0f+-%.0f" % (93 + j, per_gev[0, j], np.sqrt(per_gev[1, j])) for j in range(13)))
    four = per_gev[0, 4:8]
    c4, c9 = out["cells"]["4"], out["cells"]["9"]
    out["PV1"] = {"share_removed_cell_4": c4["share_of_the_excess_removed"], "hit": bool(c4["share_of_the_excess_removed"] > 0.5)}
    out["PV2"] = {"share_removed_cell_9": c9["share_of_the_excess_removed"], "hit": bool(c9["share_of_the_excess_removed"] > 0.5)}
    out["PV3"] = {"largest_share_of_one_bin": float(four.max() / four.sum()), "hit": bool(four.max() / four.sum() <= 0.45)}
    out["PV4"] = {"R_85_97": [c4["R_85_97"][0], c9["R_85_97"][0]], "hit": bool(abs(c4["R_85_97"][0] - 1) < 0.006 and abs(c9["R_85_97"][0] - 1) < 0.006)}
    for kk in ("PV1", "PV2", "PV3", "PV4"):
        print(kk, json.dumps(out[kk]))
    json.dump(out, open(os.path.join(HERE, "rn_z_wing_in_variance.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
