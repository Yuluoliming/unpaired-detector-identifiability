# -*- coding: utf-8 -*-
"""The Z signal per region and per cell: data minus background over the model's signal (probe; CPU, no pass).

Label: probe; my reading (Fable) of rn_z_shape.py's stored per-bin arrays; sandbox numbers, not results.
rn_z_shape.py stored, per cell and model, the data's signal per 1 GeV bin (opposite sign minus (k0 + k1 x) times same
sign, k from its three-parameter fit per cell) and the model's signal (N times the model's share).  Here they are
summed over regions; the error of a region is sqrt(sum of (d + k^2 ss)) / model.  Nothing is fitted.
Known answer KR1: the five cells summed reproduce the regions that rn_z_shape.py's own figure shows
(81-85 1.0048, 85-89 0.9935, 89-93 1.0029, 93-97 0.9929, 97-101 1.0192, read from its rings to 3e-4).
usage: python -B rn_z_regions.py -> rn_z_regions.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
TP = os.path.join(os.path.dirname(HERE), "2026-12-04_twelve_parameters_under_the_rule")
REGIONS = ((76, 81), (81, 85), (85, 89), (89, 93), (93, 97), (97, 101), (101, 106))
CELLS = (4, 8, 9, 13, 14)
z = np.load(os.path.join(HERE, "rn_z_shape.npz"))
J = json.load(open(os.path.join(HERE, "rn_z_shape.json"), encoding="utf-8"))
cache = np.load(os.path.join(TP, "layer_all_cs0", "cache.npz"))
osz, ssz = cache["os_Z"], cache["ss_Z"]
cen = z["centres"]
xn = (cen - 91.1876) / 30.0
out = {"label": "probe; Z signal per region and cell, data minus background over the model's signal", "regions": ["%d-%d" % r for r in REGIONS], "models": {}}
for t in ("zh", "zk", "q"):
    tab, sums = {}, {}
    acc = {g: {r: np.zeros(3) for r in REGIONS} for g in ("4+9", "8+13", "five")}
    for i, c in enumerate(CELLS):
        rec = J["cells"][str(c)][t]
        k = rec["k0"] + rec["k1"] * xn
        vard = osz[i, 0] + k * k * ssz[i, 0]
        sg, m = z["sig_%s_%d" % (t, c)], z["model_%s_%d" % (t, c)]
        row = {}
        for r in REGIONS:
            kk = (cen > r[0]) & (cen < r[1])
            v = np.array([sg[kk].sum(), m[kk].sum(), vard[kk].sum()])
            row["%d-%d" % r] = [float(v[0] / v[1]), float(np.sqrt(v[2]) / v[1])]
            for g in acc:
                if g == "five" or str(c) in g.split("+"):
                    acc[g][r] += v
        tab[str(c)] = row
    for g in acc:
        sums[g] = {"%d-%d" % r: [float(v[0] / v[1]), float(np.sqrt(v[2]) / v[1])] for r, v in acc[g].items()}
    out["models"][t] = {"cells": tab, "sums": sums}
    print("model %s: data signal / model signal - 1 in percent; columns %s" % (t, "  ".join(out["regions"])))
    for c in CELLS:
        print("  cell %2d  " % c + "  ".join("%+5.2f+-%.2f" % (100 * (v[0] - 1), 100 * v[1]) for v in tab[str(c)].values()))
    for g in sums:
        print("  %-7s  " % g + "  ".join("%+5.2f+-%.2f" % (100 * (v[0] - 1), 100 * v[1]) for v in sums[g].values()))
five = out["models"]["zh"]["sums"]["five"]
want = {"81-85": 1.0048, "85-89": 0.9935, "89-93": 1.0029, "93-97": 0.9929, "97-101": 1.0192}
worst = max(abs(five[k][0] - v) for k, v in want.items())
out["KR1"] = {"largest_difference": float(worst), "pass": bool(worst < 3e-4)}
print("KR1", json.dumps(out["KR1"]))
json.dump(out, open(os.path.join(HERE, "rn_z_regions.json"), "w", encoding="utf-8"), indent=1)
