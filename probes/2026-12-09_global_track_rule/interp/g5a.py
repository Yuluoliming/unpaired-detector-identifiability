# -*- coding: utf-8 -*-
"""5(a) probe: Z cells 4 + 9, data minus the fixed-template fit (delta = 0, s = 1), summed over 97-101 GeV.
Definition: the fixed-template spectral fit of gi_fit.py (OS = sum N_l T_l + (k0 + k1 x) SS), NOT the 12-04 rn_z_shape binned fit
(different fit: that one used the twelve-parameter engine with one-GeV bins).  Error: sqrt(sum of the fit's variance 'var', which holds data, template, background)."""
import sys, json, numpy as np
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\probes\2026-12-03_heldout_interpolation")
import ho_common as H
ed = H.edges("Z"); xc = 0.5 * (ed[1:] + ed[:-1])
res = json.load(open("gi_fit_results_p1.json"))["configurations"]
cur = np.load("gi_fit_curves_p1.npz")
out = {"label": "probe; exploratory; fixed-template fit, not the 12-04 binned fit", "edges": [float(ed[0]), float(ed[-1]), float(ed[1]-ed[0])], "rows": {}}
sel = (xc > 97) & (xc < 101)
for name in ["Z|all", "Z|glob", "Z|glob, SS all"]:
    ci = res[name]["index"]
    for v in ["Nnp", "N", "V1"]:
        tot = e2 = 0.0; per = {}
        for c in (4, 9):
            d = cur["%d|os|%d" % (ci, c)]; m = cur["%d|%s|%d|mu" % (ci, v, c)]; var = cur["%d|%s|%d|var" % (ci, v, c)]
            s = float((d - m)[sel].sum()); e = float(np.sqrt(var[sel].sum())); per[c] = [s, e]; tot += s; e2 += e * e
        out["rows"]["%s|%s" % (name, v)] = {"cells": per, "sum": tot, "err": float(np.sqrt(e2)), "model_sum_97_101": float(sum(cur["%d|%s|%d|mu" % (ci, v, c)][sel].sum() for c in (4, 9)))}
        print("%-16s %-4s cells4+9 97-101: %+8.0f +- %5.0f  (cell4 %+.0f cell9 %+.0f; model %.0f)" % (name, v, tot, np.sqrt(e2), per[4][0], per[9][0], out["rows"]["%s|%s" % (name, v)]["model_sum_97_101"]))
json.dump(out, open("gi_z_wing_p1.json", "w"), indent=1)
