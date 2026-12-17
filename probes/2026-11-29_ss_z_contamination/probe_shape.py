# -*- coding: utf-8 -*-
"""Bump test: does the same-sign sample have a peak at the Z mass?  A real Z with one muon's charge
mis-reconstructed would put a narrow peak at 91.1876 into dimuon_pairs_ss_v1.  Take the window
81 to 101 GeV, keep pairs with both muons above 20 GeV, histogram by 1 GeV, fit a straight line to the
bins outside 87 to 95, and report the excess in 87 to 95.

usage: python -B probe_shape.py
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

from otus_fastsim.anchors import cells as grid   # noqa: E402

CELLS = (4, 8, 9, 13, 14, 19)
EDGES = np.arange(81.0, 101.01, 1.0)
MRES = 91.1876
D = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets")


def hist():
    h_all = np.zeros(EDGES.size - 1)
    h_pt = np.zeros(EDGES.size - 1)
    for p in sorted(glob.glob(os.path.join(D, "dimuon_pairs_ss_v1", "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            keep = (np.asarray(d["nMuon"]) == 2) & (m > EDGES[0]) & (m < EDGES[-1])
            v = {k: np.asarray(d[k][keep], dtype=np.float64) for k in ("pt1", "eta1", "pt2", "eta2")}
            m = m[keep]
        cell = np.asarray(grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])["cell"])
        inc = np.isin(cell, CELLS)
        soft = np.minimum(v["pt1"], v["pt2"])
        ib = np.clip(np.searchsorted(EDGES, m, side="right") - 1, 0, EDGES.size - 2)
        h_all += np.bincount(ib[inc], minlength=EDGES.size - 1)
        h_pt += np.bincount(ib[inc & (soft > 20.0)], minlength=EDGES.size - 1)
    return h_all, h_pt


def bump(h, lo=87.0, hi=95.0):
    c = 0.5 * (EDGES[1:] + EDGES[:-1])
    out = (c < lo - 0.5) | (c > hi + 0.5)
    x = c - MRES
    A = np.vstack([np.ones(out.sum()), x[out]]).T
    coef, *_ = np.linalg.lstsq(A, h[out], rcond=None)
    pred = coef[0] + coef[1] * x
    gap = (c >= lo) & (c <= hi)
    obs = h[gap].sum()
    exp = pred[gap].sum()
    # the fit's own covariance on the summed prediction
    w = np.linalg.inv(A.T @ A)
    g = np.array([float(gap.sum()), float(x[gap].sum())])
    se = float(np.sqrt(max(g @ w @ g, 0.0) * max(coef[0], 1.0)))
    return {"obs": float(obs), "exp": float(exp), "excess": float(obs - exp),
            "sd_stat": float(np.sqrt(obs)), "sd_fit": se,
            "z": float((obs - exp) / np.sqrt(obs + se ** 2))}


def main():
    h_all, h_pt = hist()
    c = 0.5 * (EDGES[1:] + EDGES[:-1])
    print("bin centre  SS all   SS both-pT>20")
    for i in range(c.size):
        print("%9.1f %8d %8d" % (c[i], h_all[i], h_pt[i]))
    res = {"near": 5.19, "all": bump(h_all), "both_pt20": bump(h_pt),
           "counts_all": h_all.tolist(), "counts_both_pt20": h_pt.tolist(),
           "edges": EDGES.tolist()}
    for k in ("all", "both_pt20"):
        r = res[k]
        print("%-10s 87-95: observed %.0f, line %.1f, excess %+.1f +- %.1f (z %.2f)"
              % (k, r["obs"], r["exp"], r["excess"], np.hypot(r["sd_stat"], r["sd_fit"]), r["z"]))
    json.dump(res, open(os.path.join(HERE, "ss_z_shape.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
