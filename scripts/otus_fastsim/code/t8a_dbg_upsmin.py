# -*- coding: utf-8 -*-
"""Is the fixed-sigma point a genuine better minimum? Recheck with identical data."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "repo", "src"))

from otus_fastsim.anchors.fit import WINDOWS, fit_upsilon_joint

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load(cell_ids):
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
    c = np.zeros((20, nb))
    s2 = np.zeros((20, nb))
    np.add.at(c, (cell, idx), w); np.add.at(s2, (cell, idx), w * w)
    return alpha, nn, c, s2


def show(tag, res):
    p = res.params
    print("%s sigma=%.6f mu=%.5f obj=%.6e chi2=%.4e ndf=%d A=%.4g/%.4g/%.4g b0=%.4g b1=%.4g b2=%.4g nfev=%s"
          % (tag, p[4], p[3], res.objective, res.chi2, res.ndf, p[0], p[1], p[2], p[5], p[6], p[7],
             res.extra.get("nfev")))


def main() -> int:
    alpha, nn, c, s2 = load((1, 6))
    for cell in (1, 6):
        y, v = c[cell], s2[cell]
        print("=== cell", cell, "n_bins_nonzero=", int((y > 0).sum()), "sumw=%.1f" % y.sum(), "sum(v)=%.3f" % v.sum())
        # (a) fixed sigma sweep with the exact same call signature
        for s in (0.05, 0.06, 0.09, 0.12):
            res = fit_upsilon_joint(y, alpha=alpha, n=nn, sumw2=v, sigma_bounds=(s, s), tag="fix")
            show("fixed %.3f" % s, res)
        # (b) free fit started exactly at the best fixed point
        res_fix = fit_upsilon_joint(y, alpha=alpha, n=nn, sumw2=v, sigma_bounds=(0.09, 0.09), tag="fix")
        p0 = np.array(res_fix.params, dtype=float)
        res = fit_upsilon_joint(y, alpha=alpha, n=nn, sumw2=v, p0=p0, tag="p0")
        show("free@p0", res)
        # (c) multi_start as currently shipped
        from otus_fastsim.anchors.fit import multi_start
        res = multi_start(fit_upsilon_joint, y, alpha=alpha, n=nn, sumw2=v, tag="ms")
        show("multi_start", res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
