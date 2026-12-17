# -*- coding: utf-8 -*-
"""How much of the data's window variance is the background's, and what signal variance is left."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-29_background_layer"))
sys.stdout.reconfigure(encoding="utf-8")
import bg_like as L
MRES = {"Z": 91.1876, "J": 3.0969}
HALF = {"Z": 30.0, "J": 0.475}
KEYS = ("xc", "dc", "fc", "sc", "xw", "dw", "fw", "sw", "s0", "mu_b", "v_b", "var_mu", "var_v", "cov_muv", "q_b", "Vq")
A = np.load(os.path.join(ROOT, "probes", "2026-11-29_background_layer", "bg_fitlayer_arrays.npz"))
FIT = json.load(open(os.path.join(ROOT, "probes", "2026-11-29_background_layer", "bg_fitlayer.json"), encoding="utf-8"))
KB = json.load(open(os.path.join(HERE, "kbackend_theta0.json"), encoding="utf-8"))["cells"]
out = {}
print("%-5s %8s %9s %9s %9.1s %8s %9s %9s %7s %8s" % ("cell", "n_win", "raw_mean", "raw_var", "B", "B/n", "bg_var", "sig_var", "model", "ratio"))
for res in ("Z", "J"):
    out[res] = {}
    mom = KB[res]["moments"]
    for cell in sorted(set(mom) & set(FIT[res]), key=lambda s: int(s)):
        pre = "%s_%s_" % (res, cell)
        rec = {k: A[pre + k] for k in KEYS}
        fit = FIT[res][cell]["fit"]
        k0, k1, N_m = float(fit["k0"]), float(fit["k1"]), float(fit["N_m"])
        B, M1, M2, Q, ws = L._background_aggregates(rec, k0, k1, 0.0)   # all in X = m - m_res
        dw = rec["dw"]
        n_win = float(dw.sum())
        x = rec["xw"] * HALF[res]
        mean_X = float((dw * x).sum() / n_win)
        var = float((dw * (x - mean_X) ** 2).sum() / max(n_win - 1.0, 1.0))
        bm = M1 / B if B > 0 else float("nan")
        vb = (M2 - M1 * M1 / B) / B if B > 0 else float("nan")
        m_m, v_m = mom[cell]["mean"], mom[cell]["var"]
        num = var * (n_win - 1.0) - B * (vb + (bm - mean_X) ** 2)
        sig_var = num / N_m - (m_m - MRES[res] - mean_X) ** 2
        out[res][cell] = {"n_win": n_win, "raw_mean": mean_X + MRES[res], "raw_var": var, "B": B,
                          "B_over_n": B / n_win, "bg_mean": bm + MRES[res], "bg_var": vb,
                          "signal_var_implied": sig_var, "model_var": v_m, "model_mean": m_m,
                          "ratio": sig_var / v_m if v_m > 0 else float("nan")}
        print("%-5s %8.0f %9.4f %9.5f %9.1f %8.4f %9.5f %9.5f %7.5f %8.3f"
              % (res + cell, n_win, mean_X + MRES[res], var, B, B / n_win, vb, sig_var, v_m,
                 sig_var / v_m if v_m > 0 else float("nan")))
json.dump(out, open(os.path.join(HERE, "kbackend_bg_subtracted.json"), "w", encoding="utf-8"), indent=1)
print("wrote kbackend_bg_subtracted.json")
