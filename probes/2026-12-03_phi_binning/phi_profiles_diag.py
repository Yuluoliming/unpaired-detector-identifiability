# -*- coding: utf-8 -*-
"""Diagnostic print (exploratory, no test): the phi profiles of the Z mean rows after the four-parameter fit, per
(cell, class), in pulls, and how much of each group's chi2 each harmonic order of the bin's phi takes."""
import os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import phi_analyse as PA
import phi_scale_mod as PS

Rr = {}
for res in ("Z", "J"):
    S, H, D = PA.load(res); Rr[res] = PA.build(res, S, H, D)
R = PA.cat(Rr["Z"], Rr["J"])
mc = R["stat"] != "var"
f4 = PS.fit(R, mc)
idx = np.flatnonzero(mc)
res_full = np.full(R["y"].size, np.nan); res_full[idx] = f4["resid"]
w_full = np.full(R["y"].size, np.nan); w_full[idx] = f4["w"]
print("pulls per phi bin (bin 0 = [-pi, -5pi/6)), Z mean rows after the c, s fit; n = data pairs per row (median); err = row error in MeV (median, data+model)")
tot = np.zeros(7)
for c in PA.USE["Z"]:
    for cl in range(4):
        m = (R["res"] == "Z") & (R["stat"] == "mean") & (R["cell"] == c) & (R["cls"] == cl)
        if m.sum() < 12: continue
        o = np.argsort(R["phi"][m]); r = res_full[m][o]; w = w_full[m][o]; ph = -np.pi + (R["phi"][m][o] + 0.5) * np.pi / 6
        chi = float(np.sum(w * r * r))
        # harmonic decomposition: weighted LS of r on cos n phi, sin n phi for n = 1..5 and cos 6 phi, sequential gain
        gains = []
        cols = []
        prev = chi
        for n in range(1, 7):
            cols += [np.cos(n * ph)] + ([np.sin(n * ph)] if n < 6 else [])
            A = np.stack(cols, axis=1) * np.sqrt(w)[:, None]
            coef, *_ = np.linalg.lstsq(A, r * np.sqrt(w), rcond=None)
            now = float(np.sum((r * np.sqrt(w) - A @ coef) ** 2))
            gains.append(prev - now); prev = now
        tot[:6] += gains; tot[6] += chi
        print("cell %2d class %d  chi2 %6.1f  n %6.0f err %5.1f MeV  amp(max |resid|) %6.1f MeV | pulls %s | chi2 by harmonic 1..6: %s"
              % (c, cl, chi, np.median(R["n"][m]), 1e3 * np.median(1 / np.sqrt(w)), 1e3 * np.max(np.abs(r)),
                 " ".join("%+5.1f" % v for v in r * np.sqrt(w)), " ".join("%5.1f" % g for g in gains)))
print("all Z mean groups: chi2 %.1f ; by harmonic order 1..6: %s" % (tot[6], " ".join("%.1f" % g for g in tot[:6])))
