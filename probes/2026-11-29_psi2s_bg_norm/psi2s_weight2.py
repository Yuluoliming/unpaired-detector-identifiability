# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): the psi(2S) weight, second version.

psi2s_weight.py with one physical choice changed: k is fitted on the opposite-sign and same-sign histograms
ABOVE the muon steps (8 and 13 GeV), i.e. on the selection the template histogram is taken from.  The first
version fitted k on all pairs and applied it above the steps; in the four low-pT cells the same-sign pairs are
much softer than the opposite-sign ones, so that k was 32 to 50 per cent low (probes/2026-11-29_psi2s_bg_norm).
Everything else -- the window, the cells, the spectrum fit, the efficiency tables, the |y| rule, the closure --
is inherited unchanged through psi2s_weight.main().

Predictions (written before running; the first version recorded P4 as failed at 0.502):
 R1  the two-sideband and the template signals agree within 5 per cent in seven of the eight cells.
 R2  cell 17 stays the outlier, above 10 per cent (its two bands hold 381 same-sign pairs).
 R3  the data-side signal falls by 15 to 25 per cent in cells 2, 7, 12, 17 and by less than 10 per cent
     elsewhere -- the four cells where the first version recorded B 32 to 50 per cent low.
 R4  the closure Q1 to Q3 and the model-side numbers (the mean-mass shift per cell) move by less than 0.05 MeV.

usage: python -B psi2s_weight2.py [n_files]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights"))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-29_psi2s_weight"))
import jpsi_weights as W1  # noqa: E402
import psi2s_weight as PS  # noqa: E402


def fit_k_safe(os_h, ss_h, x, keep):
    """PS.fit_k, with a least-squares fallback for a singular normal matrix (very sparse same-sign histogram)."""
    try:
        return PS.fit_k(os_h, ss_h, x, keep)
    except np.linalg.LinAlgError:
        A = np.vstack([ss_h[keep], x[keep] * ss_h[keep]]).T
        w = 1.0 / np.clip(os_h[keep], 1.0, None)
        u = np.linalg.lstsq(A * w[:, None] ** 0.5, os_h[keep] * w ** 0.5, rcond=None)[0]
        chi2 = float(np.sum(((os_h[keep] - A @ u) ** 2) * w))
        return float(u[0]), float(u[1]), chi2, int(len(os_h[keep]) - 2)


def k_table_above(OS, SS):
    """k0, k1 fitted above the steps on the same selection as the template; the pooled fit stays on all pairs
    so that the known answer K1 of the first version (res_tables.json, 3.80 / 46) is still checked."""
    abo, abs_ = W1.above(OS), W1.above(SS)
    c = 0.5 * (PS.EDGES[1:] + PS.EDGES[:-1])
    x = c - PS.POLE
    keep = np.abs(x) >= PS.CORE
    win = (c >= PS.WIN[0]) & (c < PS.WIN[1])
    out, sum_o, sum_s = {}, np.zeros(c.size), np.zeros(c.size)
    for cell in PS.CELLS:
        os_h = np.histogram(OS["m"][OS["cell"] == cell], bins=PS.EDGES)[0].astype(np.float64)
        ss_h = np.histogram(SS["m"][SS["cell"] == cell], bins=PS.EDGES)[0].astype(np.float64)
        os_st = np.histogram(OS["m"][abo & (OS["cell"] == cell)], bins=PS.EDGES)[0].astype(np.float64)
        ss_st = np.histogram(SS["m"][abs_ & (SS["cell"] == cell)], bins=PS.EDGES)[0].astype(np.float64)
        if ss_st[keep].sum() <= 0.0:
            # the four cells below the muon steps hold no same-sign pair above the steps; the first version
            # also gave them B = 0 (its ss_st was empty there), so keep that and do not fit an empty template
            k0 = k1 = chi2 = 0.0
            ndf = 0
            out[cell] = {"k0": 0.0, "k1": 0.0, "chi2": 0.0, "ndf": 0, "B": 0.0,
                         "os_window": float(os_st[win].sum()), "ss_window": 0.0,
                         "ss_window_all": float(ss_h[win].sum()), "empty_above_steps": True}
            sum_o += os_h
            sum_s += ss_h
            continue
        k0, k1, chi2, ndf = fit_k_safe(os_st, ss_st, x, keep)
        B = float(np.sum((k0 + k1 * x[win]) * ss_st[win]))
        out[cell] = {"k0": k0, "k1": k1, "chi2": chi2, "ndf": ndf, "B": B,
                     "os_window": float(os_st[win].sum()), "ss_window": float(ss_st[win].sum()),
                     "ss_window_all": float(ss_h[win].sum()),
                     "k0_all": float(PS.fit_k(os_h, ss_h, x, keep)[0]), "k1_all": float(PS.fit_k(os_h, ss_h, x, keep)[1])}
        sum_o += os_h
        sum_s += ss_h
    k0, k1, chi2, ndf = PS.fit_k(sum_o, sum_s, x, keep)
    out["pooled"] = {"k0": k0, "k1": k1, "chi2": chi2, "ndf": ndf}
    return out, c, x, win


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = os.path.join(HERE, "v2")
    os.makedirs(out, exist_ok=True)
    PS.HERE = out
    PS.k_table = k_table_above
    PS.main()


if __name__ == "__main__":
    main()