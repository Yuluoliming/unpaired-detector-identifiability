# -*- coding: utf-8 -*-
"""Fixed-sigma objective scan for the collapsed C-onia Upsilon cells."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "repo", "src"))

from otus_fastsim.anchors.fit import WINDOWS, fit_upsilon_joint

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main() -> int:
    shape = json.load(open(os.path.join(PROJECT, "work", "anchors", "shape_params_v2_ups.json"), encoding="utf-8"))
    alpha, nn = float(shape["ups1s"]["alpha"]), float(shape["ups1s"]["n"])
    lo, hi, step = WINDOWS["ups"]
    nb = int(round((hi - lo) / step))
    d = np.load(os.path.join(PROJECT, "work", "closure", "chain_o_conia_ups1s.npz"))
    pre = "ups__" if "ups__global_bin" in d.files else ""
    gb = d[pre + "global_bin"].astype(np.int64)
    w = d[pre + "weight"].astype(np.float64)
    cell = gb // nb
    idx = gb - cell * nb
    counts = np.zeros((20, nb))
    sumw2 = np.zeros((20, nb))
    np.add.at(counts, (cell, idx), w)
    np.add.at(sumw2, (cell, idx), w * w)
    sigmas = [0.0005, 0.002, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.09, 0.10, 0.12, 0.15, 0.20, 0.30]
    for c in (1, 6, 11, 2):
        y, s2 = counts[c], sumw2[c]
        row = []
        for s in sigmas:
            res = fit_upsilon_joint(y, alpha=alpha, n=nn, sumw2=s2,
                                    sigma0=s, sigma_bounds=(s, s), tag="c%d" % c)
            row.append((s, res.objective, res.params[3], res.params[5]))
        print("cell %d  sumw=%.1f" % (c, y.sum()))
        for s, obj, mu, b0 in row:
            print("   sigma=%.4f  obj=%.6e  mu=%.5f  b0=%.4f" % (s, obj, mu, b0))
        best = min(row, key=lambda t: t[1])
        print("   -> best sigma=%.4f obj=%.6e" % (best[0], best[1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
