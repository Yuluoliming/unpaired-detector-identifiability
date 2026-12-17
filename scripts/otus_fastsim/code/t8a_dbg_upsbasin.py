# -*- coding: utf-8 -*-
"""Does the free fit's basin depend on the sigma start? (C-onia Upsilon cells)"""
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
    for c in (1, 6):
        y, s2 = counts[c], sumw2[c]
        print("cell", c, "sumw=%.1f" % y.sum())
        for s0 in (0.02, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.15):
            res = fit_upsilon_joint(y, alpha=alpha, n=nn, sumw2=s2, sigma0=s0, tag="c%d" % c)
            print("   start=%.3f -> sigma=%.6f mu=%.5f obj=%.6e chi2ndf=%.3f bound=%s nfev=%s"
                  % (s0, res.params[4], res.params[3], res.objective, res.chi2_ndf,
                     bool(res.at_bound), res.extra.get("nfev")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
