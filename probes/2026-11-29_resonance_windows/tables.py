# -*- coding: utf-8 -*-
"""The candidate interval tables for psi(2S) and Upsilon(1S): linear k fitted on the two control bands,
the signal the residual shows in the window, and the fraction of it that leaks into the control bands."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding="utf-8")
TABLES = {
    "psi2S": {"pole": 3.68610, "edges": np.arange(3.44, 3.9601, 0.005),
              "window": (3.5661, 3.8061), "ctrl_low": (3.4461, 3.5661), "ctrl_high": (3.8061, 3.9261)},
    "Ups1S": {"pole": 9.46030, "edges": np.arange(8.55, 10.5501, 0.02),
              "window": (9.2103, 9.7103), "ctrl_low": (8.9603, 9.2103), "ctrl_high": (9.7103, 9.9603)},
}
CELLS = [(ie, ip) for ie in range(4) for ip in range(1, 4)]
h = dict(np.load(os.path.join(HERE, "res_hist.npz")))


def wls(A, y, w):
    M = (A * w[:, None]).T @ A
    u = np.linalg.solve(M, (A * w[:, None]).T @ y)
    cov = np.linalg.inv(M)
    chi2 = float(np.sum(((y - A @ u) ** 2) * w))
    return u, cov, chi2


def bands(t):
    lo, hi = t["window"]
    half = 0.5 * (hi - lo)
    mid = 0.5 * (hi + lo)
    return lo, hi, half, mid


def analyse(name, os_rows, ss_rows):
    t = TABLES[name]
    e = t["edges"]
    c = 0.5 * (e[1:] + e[:-1])
    lo, hi, half, mid = bands(t)
    x = (c - mid) / half
    win = (c >= lo) & (c <= hi)
    cl = (c >= t["ctrl_low"][0]) & (c < t["ctrl_low"][1])
    ch = (c > t["ctrl_high"][0]) & (c <= t["ctrl_high"][1])
    ctrl = cl | ch
    f = {}
    A = np.vstack([ss_rows, x * ss_rows]).T
    u, cov, chi2 = wls(A[ctrl], os_rows[ctrl], 1.0 / np.clip(os_rows[ctrl], 1.0, None))
    ndf = int(ctrl.sum() - 2)
    pred_w = (u[0] + u[1] * x[win]) * ss_rows[win]
    sig_w = float(os_rows[win].sum() - pred_w.sum())
    f.update({"k0": float(u[0]), "k1": float(u[1]), "k0_sd": float(np.sqrt(cov[0][0])),
              "k1_sd": float(np.sqrt(cov[1][1])), "chi2_ndf": chi2 / max(ndf, 1), "ndf": ndf,
              "os_window": float(os_rows[win].sum()), "ss_window": float(ss_rows[win].sum()),
              "signal_window": sig_w, "ratio_in_window": float(os_rows[win].sum() / max(ss_rows[win].sum(), 1))})
    return f


out = {}
for name in TABLES:
    rows = analyse(name, h["os_" + name].sum(axis=0), h["ss_" + name].sum(axis=0))
    cells = []
    for j, cc in enumerate(CELLS):
        g = analyse(name, h["os_" + name][j], h["ss_" + name][j])
        g["cell"] = list(cc)
        cells.append(g)
    out[name] = {"table": TABLES[name]["window"] and {
        "pole": TABLES[name]["pole"], "window": list(TABLES[name]["window"]),
        "ctrl_low": list(TABLES[name]["ctrl_low"]), "ctrl_high": list(TABLES[name]["ctrl_high"])},
        "all": rows, "cells": cells}
    print("== %s  window %.4f-%.4f, controls %.4f-%.4f and %.4f-%.4f"
          % (name, TABLES[name]["window"][0], TABLES[name]["window"][1],
             TABLES[name]["ctrl_low"][0], TABLES[name]["ctrl_low"][1],
             TABLES[name]["ctrl_high"][0], TABLES[name]["ctrl_high"][1]))
    print("   all cells: k0 %.4f +- %.4f  k1 %+.4f  chi2/ndf %.2f (%d)  OS_window %.0f  SS_window %.0f  signal %.0f"
          % (rows["k0"], rows["k0_sd"], rows["k1"], rows["chi2_ndf"], rows["ndf"], rows["os_window"],
             rows["ss_window"], rows["signal_window"]))
    print("   ieta ipt  k0     k1      chi2/ndf  OS_win   SS_win   signal")
    for g in cells:
        print("     %d %d  %7.3f %+7.4f  %7.2f  %8.0f %8.0f %8.0f"
              % (g["cell"][0], g["cell"][1], g["k0"], g["k1"], g["chi2_ndf"], g["os_window"],
                 g["ss_window"], g["signal_window"]))
json.dump(out, open(os.path.join(HERE, "res_tables.json"), "w"), indent=1)
