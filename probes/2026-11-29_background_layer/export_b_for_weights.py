# -*- coding: utf-8 -*-
# The window's background per cell, for the formal data-stage weights: B and its sd from the layer,
# with the provenance the weight task needs (J/psi: the band-based signal subtraction; Z: if used).
#
# The sd. The layer's own fit reports the marginal sd of B (the (N_m, N_c, k0, k1) covariance mapped to B).
# K1b ran the layer's model with an INDEPENDENT template draw, which is the model the weight's k^2 S term was
# written for, and measured how the toys' B scatter compares with that reported sd: 0.95 to 1.03 for Z and
# 1.00 to 1.42 for J/psi (largest at the largest k). The number exported here is the reported sd times that
# measured factor, because the factor is the empirical calibration of the layer's error in the realistic model.
# A two-source formula (conditional k covariance plus the template's own count noise, sum (k xw)^2 sw) was
# tried: it repairs the big-k J/psi cells (pull widths 1.07 to 1.15) but under-covers Z by 2.0 to 3.3, where
# B's scatter is dominated by the correlation with the tail nuisance N_c. Its two pieces are kept below as
# diagnostics, not as the sd.
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bg_fitlayer as F

CELLS = {"Z": (4, 8, 9, 13, 14, 19), "J": (2, 3, 7, 8, 12, 13, 17, 18)}
a = np.load(F.OUTN); d = json.load(open(F.OUTJ))
k1b = json.load(open(os.path.join(HERE, "bg_like_K1b.json")))
out = {"provenance": {"layer": "probes/2026-11-29_background_layer (bg_fitlayer.py, K1 to K7, K1b)",
                      "B": "window background from the same-sign template, k0 + k1 x, tail nuisance N_c = N_m +- 20%",
                      "sd": "the layer's marginal sd of B times the factor K1b measured in the independent-template "
                            "model (bg_like_K1b.json, B_pull_sd); Z 0.95-1.03, J/psi 1.00-1.42",
                      "sB_two_source": "diagnostic only: sqrt(conditional k covariance + sum (k xw)^2 sw); repairs the "
                                       "big-k J/psi cells but under-covers Z by 2.0 to 3.3, so it is not the sd",
                      "factor_to_apply": "already applied to sB; the weight task must not apply it again"},
       "cells": {}}
for res, cells in CELLS.items():
    out["cells"][res] = {}
    for c in cells:
        ff = d[res][str(c)]["fit"]
        B, sB = a["%s_%d_B" % (res, c)]
        sw, xw = a["%s_%d_sw" % (res, c)], a["%s_%d_xw" % (res, c)]
        ck = a["%s_%d_cov_k_cond" % (res, c)]
        k0, k1 = float(ff["k0"]), float(ff["k1"])
        kn = np.clip(k0 + k1 * xw, 0.0, None)
        jb = np.array([sw.sum(), float(xw @ sw)])
        var_k = float(jb @ ck @ jb)
        var_t = float(kn ** 2 @ sw)
        fac = float(k1b.get("%s_%d" % (res, c), {}).get("B_pull_sd", float("nan")))
        out["cells"][res][str(c)] = {"B": float(B), "sB": float(sB * fac), "sB_unscaled": float(sB),
                                      "k1b_factor": fac,
                                      "sB_k_only": float(np.sqrt(var_k)), "sB_template": float(np.sqrt(var_t)),
                                      "sB_two_source": float(np.sqrt(var_k + var_t)),
                                      "N_m": float(ff["N_m"]),
                                      "k0": float(ff["k0"]), "k1": float(ff["k1"]),
                                      "B_over_window": float(ff.get("B_over_window", float("nan"))),
                                      "B_is_negative": bool(ff["B"] <= 0)}
# what the probe run of the weight (v5) used for B, for the record: share_k_linear times the window's
# same-sign-over-opposite-sign normalisation, from probes/2026-11-28_background_unified/ss_template.json
try:
    sst = json.load(open(os.path.join(HERE, "..", "2026-11-28_background_unified", "ss_template.json")))["data"]["J"]
    e = np.round(np.arange(2.60, 3.5501, 0.01), 2)
    cc = 0.5 * (e[1:] + e[:-1])
    win = (cc > 2.95) & (cc < 3.25)
    jc = (2, 3, 7, 8, 12, 13, 17, 18)
    for i, c in enumerate(jc):
        n_win = float(a["J_%d_dw" % c].sum())
        b5 = float(sst[str(c)]["share_k_linear"]) * n_win
        v = out["cells"]["J"][str(c)]
        v["B_in_the_v5_probe"] = b5
        v["B_layer_over_probe_minus_one"] = float(v["B"] / b5 - 1.0) if b5 else float("nan")
except Exception as ex:                       # keep the export usable if the probe file moved
    out["provenance"]["B_in_the_v5_probe"] = "not computed: %s" % ex

json.dump(out, open(os.path.join(HERE, "b_for_weights.json"), "w"), indent=1)
print("cell | B | sB | factor | sB_two_source | B/window %")
for res in ("Z", "J"):
    for c, v in out["cells"][res].items():
        print(" %-2s %3s | %9.1f | %7.1f | %5.3f | %7.1f | %6.2f" % (res, c, v["B"], v["sB"], v["k1b_factor"],
              v["sB_two_source"], 100.0 * v["B_over_window"]))
