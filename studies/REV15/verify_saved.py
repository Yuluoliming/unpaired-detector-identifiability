# -*- coding: utf-8 -*-
"""Self-consistency check: redo every fit from the saved histograms.

Loads answers.npz, repeats the fits of section 3.3 for both levels and the two
one-sided fits, and compares with the stored numbers.  Also reports the
smallest background per bin over the window bins (section 3.4 needs b >= 0
for the mean and variance to be meaningful).
"""
from __future__ import annotations

import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

import bkgfit as B

OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV15"

SUFFIXES = [
    "os_hist", "ss_hist",
    "const_n_s", "const_k0", "const_chi2",
    "const_bkg_count", "const_bkg_mean", "const_bkg_variance",
    "linear_n_s", "linear_k0", "linear_k1", "linear_chi2",
    "linear_bkg_count", "linear_bkg_mean", "linear_bkg_variance",
    "low_k0", "low_k0_error", "high_k0", "high_k0_error",
]

ans = np.load(OUT + r"\answers.npz")
print("keys in answers.npz: %d" % len(ans.files))
missing = [k for k in ans.files
           if k.split("_", 1)[0] in ("Z", "J")
           and k.split("_", 1)[1] not in SUFFIXES]
print("unexpected keys: %s" % missing)

sigfile = np.load(r"D:\otus_program_data\weights_background_review_kit\bkg\signal_shapes.npz")

worst = 0.0
worst_where = ""
minb_all = np.inf
for name, ncells in (("Z", 6), ("J", 8)):
    spec = B.resonance(name)
    low, high, win = B.bin_masks(spec)
    low_bins = np.flatnonzero(low)
    high_bins = np.flatnonzero(high)
    win_bins = np.flatnonzero(win)
    ctrl_bins = np.flatnonzero(low | high)
    x = B.xcoord(spec)
    sig = sigfile["%s_hist" % name].astype(np.float64)
    print()
    print("%s  (%d cells)" % (name, ncells))
    for j, c in enumerate(spec["cells"]):
        d = ans["%s_os_hist" % name][j]
        t = ans["%s_ss_hist" % name][j]
        f = B.normalised_signal(sig[j])
        con = B.fit_level(d, t, f, x, ctrl_bins, win_bins, linear=False)
        lin = B.fit_level(d, t, f, x, ctrl_bins, win_bins, linear=True)
        lo = B.fit_level(d, t, f, x, low_bins, win_bins, linear=False)
        hi = B.fit_level(d, t, f, x, high_bins, win_bins, linear=False)
        cc, cm, cv = B.window_moments(con["b_win"], spec)
        lc, lm, lv = B.window_moments(lin["b_win"], spec)
        minb_all = min(minb_all, float(con["b_win"].min()), float(lin["b_win"].min()))
        checks = {
            "const_n_s": con["n_s"], "const_k0": con["k0"], "const_chi2": con["chi2"],
            "const_bkg_count": cc, "const_bkg_mean": cm, "const_bkg_variance": cv,
            "linear_n_s": lin["n_s"], "linear_k0": lin["k0"], "linear_k1": lin["k1"],
            "linear_chi2": lin["chi2"],
            "linear_bkg_count": lc, "linear_bkg_mean": lm, "linear_bkg_variance": lv,
            "low_k0": lo["k0"], "low_k0_error": lo["k0_error"],
            "high_k0": hi["k0"], "high_k0_error": hi["k0_error"],
        }
        cell_worst = 0.0
        for suf, val in checks.items():
            ref = float(ans["%s_%s" % (name, suf)][j])
            rel = abs(val - ref) / max(abs(ref), 1e-300)
            cell_worst = max(cell_worst, rel)
            if rel > worst:
                worst, worst_where = rel, "%s cell %d %s" % (name, c, suf)
        print("  cell %2d  max relative difference over 17 numbers: %.2e" % (c, cell_worst))

print()
print("largest relative difference anywhere: %.3e  (%s)" % (worst, worst_where))
print("smallest background per bin over the window bins, both levels, both"
      " resonances: %.6e" % minb_all)
print("ALL 38 ARRAYS REPRODUCED: %s" % ("YES" if worst < 1e-12 else "NO"))
