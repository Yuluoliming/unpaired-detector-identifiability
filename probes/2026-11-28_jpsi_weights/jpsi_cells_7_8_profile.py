# -*- coding: utf-8 -*-
"""Probe (numbers not to be quoted): follow-up of jpsi_cells_7_8.py.

That run: the variance of cells 7 and 8 is off by the same amount with three independent pseudo-data sets (so not
their size), and stays (0.47, 0.59 of the data's error) with the "plain" truth: a smooth spectrum and nothing
else.  So the found weights differ from the true ones in some variable that the tables do not resolve.
Here: with the plain truth on set a, the ratio  found weight / true weight  of the model rows in a cell (window,
above the steps), profiled in generator-level variables, 10 bins of equal true weight each.  A flat profile (1)
means the tables describe that variable; a slope shows what is missed.  No kernel, no GPU.

Written before looking (2026-11-28, 16:20):
 P1  in cells 7 and 8 the profile against |eta| of one of the muons (or against the pair's |y|) has an end-to-end
     slope above 3%; against the muon pT it is below 1%.  Probability 0.5.
 P2  the forward cells 17, 18 (which pass) have no profile with an end-to-end slope above 2%.  Probability 0.5.

usage: python -B jpsi_cells_7_8_profile.py
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jpsi_cells_7_8 as J  # noqa: E402

W1, V3, P2, Y5 = J.W1, J.V3, J.P2, J.Y5
NQ = 10


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    files = sorted(glob.glob(os.path.join(W1.DATA, "hi_*.bin")))
    M, B = W1.load(files[:100], "model_hi_000_100"), W1.load(files[100:130], "pseudo_hi_100_130")
    b = (M["pt_pre"] / 30.0) ** 4
    D = P2.load_data()
    n_data = D["w"][W1.above(D)].sum()
    wb = J.truth(B, (B["pt_pre"] / 30.0) ** 4, "plain")
    win = (B["mass"] >= 2.95) & (B["mass"] < 3.25)
    Dk = W1.sub(B, win)
    Dk["w"] = wb[win] * (n_data / wb[win & W1.above(B)].sum())
    r, w, t1, t2, rounds, move = V3.chain(Dk, M, b, Y5)
    wt = J.truth(M, b, "plain")
    soft1 = M["pt1"] < M["pt2"]
    var = {"|y| of the pair before radiation": M["absy_pre"], "pT of the pair before radiation": M["pt_pre"], "softer muon pT": M["mu_lo"], "harder muon pT": M["mu_hi"],
           "|eta| of the softer muon": np.abs(np.where(soft1, M["eta1"], M["eta2"])).astype(np.float64), "|eta| of the harder muon": M["abs_eta_hi"],
           "opening angle in phi": M["dphi"], "mean muon pT": M["pbar"], "mean |eta| of the two muons": 0.5 * (np.abs(M["eta1"]) + np.abs(M["eta2"])).astype(np.float64),
           "cos(theta*)": M["cos"]}
    base = (M["mass"] >= 2.95) & (M["mass"] < 3.25) & W1.above(M) & (w > 0)
    res = {}
    for cell in (7, 8, 2, 12, 17, 18):
        k = base & (M["cell"] == cell)
        f, t = w[k], wt[k]
        f = f * (t.sum() / f.sum())
        print("\n=== cell %d: %d rows ; ratio found / true weight in ten bins of equal true weight ; last column: last bin minus first ===" % (cell, k.sum()))
        res[str(cell)] = {}
        for name, x in var.items():
            xv = x[k]
            order = np.argsort(xv, kind="stable")
            cum = np.cumsum(t[order]) / t.sum()
            ib = np.minimum((cum * NQ).astype(np.int64), NQ - 1)
            rf, rt = np.bincount(ib, weights=f[order], minlength=NQ), np.bincount(ib, weights=t[order], minlength=NQ)
            ratio = rf / rt
            edges = [float(xv[order][0])] + [float(xv[order][np.searchsorted(cum, q / NQ, side="left").clip(0, xv.size - 1)]) for q in range(1, NQ + 1)]
            res[str(cell)][name] = {"ratio": ratio.tolist(), "bin_edges": edges, "end_to_end": float(ratio[-1] - ratio[0]), "largest_departure": float(np.abs(ratio - 1).max())}
            print(" %-34s %s | %+.4f   (range %.3g to %.3g)" % (name, " ".join("%.4f" % v for v in ratio), ratio[-1] - ratio[0], edges[0], edges[-1]))
    with open(os.path.join(HERE, "jpsi_cells_7_8_profile.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
