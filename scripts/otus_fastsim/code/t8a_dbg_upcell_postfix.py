# -*- coding: utf-8 -*-
"""Post-fix re-check of the C-onia Upsilon O-chain per-cell fits.

Run after the fit.py defect fix (multi_start / objective) to determine whether
the earlier sigma-collapse was an optimizer defect or a genuine pathology.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "repo", "src"))

from otus_fastsim.anchors.fit import WINDOWS, fit_upsilon_joint, multi_start

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NPZ = os.path.join(PROJECT, "work", "closure", "chain_o_conia_ups1s.npz")


def main() -> int:
    shape = json.load(open(os.path.join(PROJECT, "work", "anchors", "shape_params_v2_ups.json"), encoding="utf-8"))
    alpha = float(shape["ups1s"]["alpha"])
    nn = float(shape["ups1s"]["n"])
    lo, hi, step = WINDOWS["ups"]
    nb = int(round((hi - lo) / step))
    d = np.load(NPZ)
    pre = "ups__" if "ups__global_bin" in d.files else ""
    gb = d[pre + "global_bin"].astype(np.int64)
    w = d[pre + "weight"].astype(np.float64)
    cell = gb // nb
    idx = gb - cell * nb
    counts = np.zeros((20, nb))
    sumw2 = np.zeros((20, nb))
    np.add.at(counts, (cell, idx), w)
    np.add.at(sumw2, (cell, idx), w * w)
    print("alpha=%.5f n=%.4f bins=%d entries=%d" % (alpha, nn, nb, gb.size))
    print("cell  sumw     nonzero  sigma      mu        obj        chi2_ndf  best_start  n_at_bound")
    for c in (1, 6, 11, 2, 7, 12, 3, 8, 13):
        y = counts[c]
        s2 = sumw2[c]
        if y.sum() <= 0:
            continue
        res = multi_start(fit_upsilon_joint, y, alpha=alpha, n=nn, sumw2=s2, tag="c%d" % c)
        p = res.params
        print("%4d %9.1f %7d  %.6f  %.6f  %.6e  %.4f  %6s  %s" % (
            c, y.sum(), np.count_nonzero(y), p[4], p[3], res.objective, res.chi2_ndf,
            res.extra.get("sigma0_best"), res.at_bound))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
