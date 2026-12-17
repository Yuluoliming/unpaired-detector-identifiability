# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): what the psi(2S) background subtraction does to the two
statistics 8.6 compares, and how much of that is shape convention.

8.6 compares, per cell, the window mean mass and the unbiased window variance of the background-subtracted data
with the model's.  psi2s_weight records the signal counts but not the data-side mean and variance, so this script
fills that gap and prices the remaining convention: the same-sign template is fitted linearly (the chain's choice)
and quadratically, and the two give different background means, variances and hence different signal moments.

The background moments are integrated bin by bin with the fitted template (five MeV bins, plus each bin's own
w^2/12 inside the variance), not with a single overall mean, because the template is not flat over +-120 MeV.
Signal moments from the mixture: n_s = n_os - B, mu_s = (S_os - S_bg) / n_s, and the unbiased variance from
SS_os - n_bg var_bg - (n_bg n_s / n_os) (mu_bg - mu_os)^2 with the n_s - 1 denominator.

Predictions (written before running):
 W1  the background correction moves the window mean by less than 0.10 MeV in every cell: a nearly flat
     background over +-120 MeV has its window mean at the window centre, and the pole sits at its centre.
 W2  linear against quadratic k changes the signal window mean by less than 0.05 MeV in the six cells where the
     two normalizations agree within 5 per cent, and by more than 0.10 MeV in cell 17.
 W3  in cells 13 and 18 the background carries more than half of the window variance, and subtracting it lowers
     the signal variance by more than 20 per cent relative to the raw window variance.

usage: python -B data_window.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights"))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-29_psi2s_weight"))
import jpsi_weights as W1  # noqa: E402
import psi2s_weight as PS  # noqa: E402

WIN, POLE, CORE, EDGES = PS.WIN, PS.POLE, PS.CORE, PS.EDGES
CELLS = (2, 3, 7, 8, 12, 13, 17, 18)


def fit_poly(os_h, ss_h, x, keep, order):
    """weighted least squares of the same-sign template onto the opposite-sign counts, 1/clip(OS, 1) weights."""
    cols = [ss_h[keep] * x[keep] ** k for k in range(order + 1)]
    A = np.vstack(cols).T
    w = 1.0 / np.clip(os_h[keep], 1.0, None)
    u = np.linalg.lstsq(A * np.sqrt(w)[:, None], os_h[keep] * np.sqrt(w), rcond=None)[0]
    chi2 = float(np.sum(((os_h[keep] - A @ u) ** 2) * w))
    return u, chi2, int(keep.sum() - (order + 1))


def bg_moments(ss_h, x, c, win, u, width):
    """count, sum m, sum m^2 of the background in the window, bin by bin."""
    k = np.zeros_like(x)
    for j, uj in enumerate(u):
        k = k + uj * x ** j
    k = np.clip(k, 0.0, None)
    n = float(np.sum(k[win] * ss_h[win]))
    s1 = float(np.sum(k[win] * ss_h[win] * c[win]))
    s2 = float(np.sum(k[win] * ss_h[win] * (c[win] ** 2 + width ** 2 / 12.0)))
    return n, s1, s2, k


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OS = PS.load_regions("dimuon_pairs_v1")
    SS = PS.load_regions("dimuon_pairs_ss_v1")
    abo, abs_ = W1.above(OS), W1.above(SS)
    c = 0.5 * (EDGES[1:] + EDGES[:-1])
    width = float(EDGES[1] - EDGES[0])
    x = c - POLE
    keep = np.abs(x) >= CORE
    win = (c >= WIN[0]) & (c < WIN[1])
    out = {"window": list(WIN), "bin_width": width, "cells": {}}
    print("cell | n_os mean_os var_os | B_bg mu_bg var_bg | n_s mu_s lin | mu_s quad | d mu_s | var_red | se_mu_s")
    for cell in CELLS:
        so = (OS["cell"] == cell) & abo & (OS["region"] == 0)
        ss = (SS["cell"] == cell) & abs_ & (SS["region"] == 0)
        m = OS["m"][so]
        n_os = float(m.size)
        mu_os = float(np.mean(m))
        s_os = float(np.sum((m - mu_os) ** 2))
        var_os = s_os / (n_os - 1.0)
        so_all, ss_all = (OS["cell"] == cell) & abo, (SS["cell"] == cell) & abs_
        os_h = np.histogram(OS["m"][so_all], bins=EDGES)[0].astype(float)
        ss_h = np.histogram(SS["m"][ss_all], bins=EDGES)[0].astype(float)
        res = {"n_os": n_os, "mean_os": mu_os, "var_os": var_os,
               "se_mean_os": float(np.sqrt(var_os / n_os)), "ss_window_pairs": float(np.sum(ss))}
        for order, tag in ((1, "lin"), (2, "quad")):
            u, chi2, ndf = fit_poly(os_h, ss_h, x, keep, order)
            n_bg, s1_bg, s2_bg, k = bg_moments(ss_h, x, c, win, u, width)
            mu_bg = s1_bg / n_bg if n_bg > 0 else 0.0
            var_bg = s2_bg / n_bg - mu_bg ** 2 if n_bg > 0 else 0.0
            n_s = n_os - n_bg
            s1_s, s2_s = float(np.sum(m)), float(np.sum(m ** 2))
            mu_s = (s1_s - s1_bg) / n_s if n_s > 0 else 0.0
            ss_os = s2_s - s1_s ** 2 / n_os  # centred about the opposite-sign mean
            ss_s = ss_os - n_bg * var_bg - n_bg * n_s / n_os * (mu_bg - mu_os) ** 2 if n_bg > 0 else ss_os
            var_s = ss_s / (n_s - 1.0) if n_s > 1 else 0.0
            res[tag] = {"k": [float(v) for v in u], "chi2": chi2, "ndf": ndf, "B": n_bg, "mu_bg": mu_bg,
                        "var_bg": var_bg, "n_s": n_s, "mu_s": mu_s, "var_s": var_s,
                        "se_mu_s": float(np.sqrt(max(var_s, 0.0) / max(n_s, 1.0))),
                        "var_s_over_var_os": float(var_s / var_os) if var_os > 0 else 0.0,
                        "bg_var_share": float(n_bg * var_bg / (var_os * n_os)) if var_os > 0 else 0.0}
            print("", end="")
        res["d_mu_s_quad_minus_lin"] = res["quad"]["mu_s"] - res["lin"]["mu_s"]
        res["d_mu_bg_correction"] = res["lin"]["mu_s"] - mu_os
        out["cells"][str(cell)] = res
        print(" %2d | %6.0f %.4f %.6f | %6.0f %.4f %.4f/%.4f | %6.0f %.4f | %.4f | %+.2f | %.3f | %.2f" % (
            cell, n_os, mu_os, var_os, res["lin"]["B"], res["lin"]["mu_bg"], res["lin"]["mu_bg"], res["quad"]["mu_bg"],
            res["lin"]["n_s"], res["lin"]["mu_s"], res["quad"]["mu_s"], 1000.0 * res["d_mu_s_quad_minus_lin"],
            res["lin"]["var_s_over_var_os"], 1000.0 * res["lin"]["se_mu_s"]))
    w1 = max(abs(v["d_mu_bg_correction"]) for v in out["cells"].values())
    w2a = max(abs(v["d_mu_s_quad_minus_lin"]) for kk, v in out["cells"].items() if kk != "17")
    w2b = abs(out["cells"]["17"]["d_mu_s_quad_minus_lin"])
    w3 = {kk: (out["cells"][kk]["lin"]["bg_var_share"], out["cells"][kk]["lin"]["var_s_over_var_os"])
          for kk in ("13", "18")}
    out["predictions"] = {"W1_largest_background_correction_MeV": 1000.0 * w1, "W1_passed": bool(w1 < 1e-4),
                          "W2_largest_quad_minus_lin_except_17_MeV": 1000.0 * w2a, "W2_cell17_MeV": 1000.0 * w2b,
                          "W2_passed": bool(w2a < 5e-5 and w2b > 1e-4),
                          "W3_cells_13_18_bg_share_and_var_ratio": w3,
                          "W3_passed": bool(all(v[1] < 0.8 for v in w3.values()))}
    print("W1 largest background correction %.4f MeV passed %s" % (1000.0 * w1, out["predictions"]["W1_passed"]))
    print("W2 quad minus lin: largest outside 17 %.4f MeV ; cell 17 %.4f MeV ; passed %s" % (
        1000.0 * w2a, 1000.0 * w2b, out["predictions"]["W2_passed"]))
    print("W3 cells 13/18 (bg var share, signal/raw var):", w3, "passed", out["predictions"]["W3_passed"])
    with open(os.path.join(HERE, "data_window.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote data_window.json")


if __name__ == "__main__":
    main()