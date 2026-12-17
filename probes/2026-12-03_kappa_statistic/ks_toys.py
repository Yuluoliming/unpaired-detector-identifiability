# -*- coding: utf-8 -*-
"""Known-answer toys of the kappa-statistic sandbox: which statistic returns the core's kappa when the pseudo-data
carry a tail the model does not have?  (probe, sandbox; no real data's kappa is read here)

Pseudo-data, per J/psi cell: signal = the model's own 1 MeV histogram at kappa = 0.09, shifted by -2 MeV, with the
data's number of signal pairs in the frozen window; background = the control bands' line times the data's same-sign
histogram; opposite-sign counts Poisson around their sum, and a fresh Poisson copy of the same-sign histogram as the
template the analysis subtracts.  The solver is given the nodes kappa = 0, 0.06, 0.12, 0.18 only, so the truth (0.09)
lies between its nodes (twice the spacing the data scan will have).  Three worlds:
  none    no tail: every statistic must return 0.09 with a correct error
  gauss   3 percent of the signal moved into a Gaussian of sigma 120 MeV centred on the peak (a symmetric tail)
  low     3 percent moved into an exponential towards low mass, decay length 60 MeV (a one-sided tail)
The tails are illustrations: the shape of the data's tail is not known.  200 toys per cell and world, seed 20261231.

Run 1 (ks_toys_run1_pchip.json, windows in MeV, truth on a node, monotone interpolation of the chi2 profile):
  KS0 passed (2.2e-5).  KS1 failed: the two shape fits had pull widths 0.39 and 0.69 because a monotone interpolant has
  no minimum between nodes (the fit returned the node), and the narrowest window (30 MeV) had width 1.12.
  K1 failed in two of eight cells (bias 0.023 and 0.021 in cells 17, 18; the other six 0.033 to 0.125).  K2 failed
  (bias at 60 MeV 0.011 to 0.016, line 0.01).  K3 not readable (the same defect).  K4 passed.
Run 2 (this file): the defect repaired, windows in units of the cell's sigma68.

Known answers (lines written before run 2, 2026-12-03):
  KS0  the background in the frozen window from the 1 MeV histograms, sum k(x) ss, equals ctrl_only.json's B within
       1e-3 (the line is evaluated at 1 MeV instead of 10 MeV bin centres; counts are the same).
  KS1' world "none", pooled over the eight cells: |mean pull| < 0.15 and pull width within 0.90-1.10 for the frozen
       window, every window of at least 1.25 sigma68, and the two shape fits.
Predictions for run 2 (probability; written after run 1's window results were seen, so only the shape fits are blind):
  K5 (0.7)  shape fit, background scale free, world "gauss": |bias| < 0.005 in the six cells 2, 3, 7, 8, 12, 13.
  K6 (0.5)  the same in world "low".
  K7 (0.6)  at 2 sigma68 the "gauss" bias is below 0.02 in all eight cells, and the statistical spread is below the
            frozen window's in the six cells 2 to 13.
usage: python -B ks_toys.py -> ks_toys.json
"""
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ks_lib as L  # noqa: E402

SEED, NTOY = 20261231, 200
NODES, K_INDEX, SHIFT_TRUE = (0, 2, 4, 6), 3, -0.002
WORLDS = {"none": None, "gauss": (0.03, "gauss", 0.120), "low": (0.03, "low", 0.060)}
STATS = L.WNAMES + ["shape_b1", "shape_bfree"]


def one(inp, G, cell, os_h, ss_h):
    """All statistics on one (pseudo-)dataset of one cell: arrays kappa, sigma in the order of STATS."""
    kap, sig = [], []
    for name in L.WNAMES:
        if name not in G["windows"]:
            kap.append(np.nan)
            sig.append(np.nan)
            continue
        st = L.window_stats(inp, os_h, ss_h, cell["k"], G["windows"][name][0])
        r = L.kappa_from_window(st, G["windows"][name], G["kn"])
        kap.append(r["kappa"])
        sig.append(r["sigma"])
    for b_free in (False, True):
        r = L.shape_fit(inp, os_h, ss_h, cell["k"], G, b_free)
        kap.append(r["kappa"])
        sig.append(r["sigma"])
    return np.array(kap), np.array(sig)


def main():
    t0 = time.time()
    inp = L.load()
    ktrue = float(inp["kgrid"][K_INDEX])
    win = (inp["centres"] > 2.95) & (inp["centres"] < 3.25)
    rng = np.random.default_rng(SEED)
    out = {"label": "probe, sandbox; toys only", "stats": STATS, "kappa_true": ktrue, "shift_true": SHIFT_TRUE,
           "n_toy": NTOY, "seed": SEED, "solver_nodes": [float(inp["kgrid"][i]) for i in NODES],
           "worlds": {k: (list(v) if v else None) for k, v in WORLDS.items()}, "cells": {}}
    ks0 = 0.0
    allp = []
    for c in L.CELLS:
        cell = inp["cells"][c]
        G = L.model_grids(inp, c, NODES)
        b_win = float((cell["k"] * cell["ss"])[win].sum())
        ks0 = max(ks0, abs(b_win / cell["B_ctrl"] - 1.0))
        n_sig = float(cell["os"][win].sum() - b_win)
        bkg = np.clip(cell["k"], 0.0, None) * cell["ss"]
        rec = {"n_signal_window": n_sig, "bkg_share_window": b_win / float(cell["os"][win].sum()),
               "sigma68_MeV": 1e3 * G["sigma68"], "windows_MeV": {k: (None if v is None else 1e3 * v) for k, v in G["wlist"].items()},
               "worlds": {}}
        for wname, tail in WORLDS.items():
            mu = L.truth_signal(inp, G["cums"], K_INDEX, SHIFT_TRUE, n_sig, tail) + bkg
            K, S = np.empty((NTOY, len(STATS))), np.empty((NTOY, len(STATS)))
            for t in range(NTOY):
                K[t], S[t] = one(inp, G, cell, rng.poisson(mu).astype(float), rng.poisson(cell["ss"]).astype(float))
            pull = (K - ktrue) / S
            if wname == "none":
                allp.append(pull)
            nw = len(L.WNAMES)
            with np.errstate(invalid="ignore"):
                rec["worlds"][wname] = {"bias": (np.nanmean(K, 0) - ktrue).tolist(), "sd": np.nanstd(K, 0, ddof=1).tolist(),
                                        "mean_sigma": np.nanmean(S, 0).tolist(), "pull_mean": np.nanmean(pull, 0).tolist(),
                                        "pull_width": np.nanstd(pull, 0, ddof=1).tolist(),
                                        "n_nan": np.isnan(K).sum(0).tolist(),
                                        "diff_to_next_sd": np.nanstd(K[:, :nw - 1] - K[:, 1:nw], 0, ddof=1).tolist(),
                                        "diff_to_shape_bfree_sd": np.nanstd(K[:, :nw] - K[:, [nw + 1]], 0, ddof=1).tolist()}
        out["cells"][str(c)] = rec
        print("cell %2d  signal pairs %7.0f  background share %.3f  sigma68 %.1f MeV  windows (MeV) %s   %.0f s"
              % (c, n_sig, rec["bkg_share_window"], rec["sigma68_MeV"],
                 " ".join("-" if v is None else "%.0f" % v for v in rec["windows_MeV"].values()), time.time() - t0), flush=True)
    with np.errstate(invalid="ignore"):
        P = np.concatenate(allp)
        pm, pw = np.nanmean(P, 0), np.nanstd(P, 0, ddof=1)
    out["pooled_none"] = {"pull_mean": pm.tolist(), "pull_width": pw.tolist()}
    print("\nKS0 %.1e" % ks0)
    print("world none, pooled pulls (mean / width):  " + "  ".join("%s %+.2f/%.2f" % (s, a, b) for s, a, b in zip(STATS, pm, pw)))
    for wname in WORLDS:
        print("\nworld %-5s  bias of kappa (x 1e3) per cell   |  spread of one toy (x 1e3)" % wname)
        print("  cell " + " ".join("%7s" % s[:7] for s in STATS) + "  | " + " ".join("%6s" % s[:6] for s in STATS))
        for c in L.CELLS:
            r = out["cells"][str(c)]["worlds"][wname]
            print("  %4d " % c + " ".join("%+7.1f" % (1e3 * v) for v in r["bias"]) + "  | " + " ".join("%6.1f" % (1e3 * v) for v in r["sd"]))
    g = lambda c, w, s: out["cells"][str(c)]["worlds"][w]["bias"][STATS.index(s)]
    sd = lambda c, w, s: out["cells"][str(c)]["worlds"][w]["sd"][STATS.index(s)]
    judged = [i for i, s in enumerate(STATS) if s in ("frozen", "n4.00", "n3.50", "n3.00", "n2.50", "n2.00", "n1.50", "n1.25", "shape_b1", "shape_bfree")]
    six = (2, 3, 7, 8, 12, 13)
    tests = {"KS0": bool(ks0 < 1e-3),
             "KS1'": bool(np.all(np.abs(pm[judged]) < 0.15) and np.all((pw[judged] > 0.90) & (pw[judged] < 1.10))),
             "K5": bool(all(abs(g(c, "gauss", "shape_bfree")) < 0.005 for c in six)),
             "K6": bool(all(abs(g(c, "low", "shape_bfree")) < 0.005 for c in six)),
             "K7": bool(all(abs(g(c, "gauss", "n2.00")) < 0.02 for c in L.CELLS) and all(sd(c, "none", "n2.00") < sd(c, "none", "frozen") for c in six))}
    out["KS0"], out["tests"], out["wall_s"] = ks0, tests, time.time() - t0
    print("\n", tests, " %.0f s" % (time.time() - t0))
    with open(os.path.join(HERE, "ks_toys.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
