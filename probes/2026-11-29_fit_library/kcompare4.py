# -*- coding: utf-8 -*-
"""The data's signal variance inside the window against the model's, with the window's own signal count.

kcompare3.py removed the background's sum of squares from the data's and then divided by N_m.  N_m is the
background layer's signal yield over the whole fitted mass range (window plus control bands); the signal
inside the window is fw * N_m = n_win - B.  The quotient was therefore low by the window share fw, cell by
cell, and fw is 0.84 to 0.95 on the Z (0.965 to 0.981 on the J/psi).  kcompare3.py also subtracted the
MODEL's mean offset from the data mean where the signal's own offset belongs; that term is 0.1 to 0.2 per
cent and is corrected here as well.

The mixture, per cell, in X = m - m_res:
    n = S + B
    n * mean          = S * ms + B * mb
    (n - 1) * var     = S * (vs + (ms - mean)^2) + B * (vb + (mb - mean)^2)
with (n, mean, var) the data's window, (B, mb, vb) the same-sign template scaled by the fitted k, and
(S, ms, vs) the signal.  kcompare3.py and its output file are left as they were.

Known answers.  They are regression checks, not predictions: a scratch version of this calculation had
been run on every cell before this file was written.
  KA1  (n_win - B) / N_m equals the stored window share sum(fw) to 1e-3 in every cell;
  KA2  the corrected ratio equals kcompare3's ratio / fw to 1 per cent in every cell (what is left is the
       mean-offset term);
  KA3  the signal's window mean minus the model's reproduces the recorded mixture displacement of the Z
       cells 4/8/9/13/14, +51.5/+80.4/+54.5/+90.7/+60.8 MeV (model minus data), to 2 MeV.
"""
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
OLD = json.load(open(os.path.join(HERE, "kbackend_bg_subtracted.json"), encoding="utf-8"))
KA3 = {"4": 51.5, "8": 80.4, "9": 54.5, "13": 90.7, "14": 60.8}


def signal_moments(n, mean, var, B, mb, vb):
    """Count, mean and variance of the signal in the window, from the mixture identities in the docstring."""
    S = n - B
    ms = (n * mean - B * mb) / S
    vs = (var * (n - 1.0) - B * (vb + (mb - mean) ** 2)) / S - (ms - mean) ** 2
    return S, ms, vs


def ratio_error(n, var, S, vs, B, sB, mb, vb, ms, mean, v_model):
    """One standard error of ratio = vs / v_model.  Returns nan until it is written.

    TODO(human): decide which sources enter and combine them.  See the request in the conversation.
    """
    return float("nan")


out, ka = {}, {"KA1": 0.0, "KA2": 0.0, "KA3": 0.0}
print("%-5s %9s %7s %9s %9s %9s %8s %8s %8s %9s" % ("cell", "S", "fw", "sig_var", "model", "ratio", "+-", "old", "old/fw", "ms-mm MeV"))
for res in ("Z", "J"):
    out[res] = {}
    mom = KB[res]["moments"]
    for cell in sorted(set(mom) & set(FIT[res]), key=int):
        pre = "%s_%s_" % (res, cell)
        rec = {k: A[pre + k] for k in KEYS}
        fit = FIT[res][cell]["fit"]
        k0, k1, N_m, sB = float(fit["k0"]), float(fit["k1"]), float(fit["N_m"]), float(fit["sB"])
        B, M1, M2, Q, ws = L._background_aggregates(rec, k0, k1, 0.0)        # all in X = m - m_res
        dw = rec["dw"]
        n = float(dw.sum())
        x = rec["xw"] * HALF[res]
        mean = float((dw * x).sum() / n)
        var = float((dw * (x - mean) ** 2).sum() / (n - 1.0))
        mb = M1 / B
        vb = (M2 - M1 * M1 / B) / B
        fw = float(np.sum(rec["fw"]))
        S, ms, vs = signal_moments(n, mean, var, B, mb, vb)
        m_m, v_m = mom[cell]["mean"], mom[cell]["var"]
        ratio = vs / v_m
        err = ratio_error(n, var, S, vs, B, sB, mb, vb, ms, mean, v_m)
        old = OLD[res][cell]["ratio"]
        d_mean = 1e3 * (ms + MRES[res] - m_m)
        ka["KA1"] = max(ka["KA1"], abs(S / N_m - fw))
        if np.isfinite(old):
            ka["KA2"] = max(ka["KA2"], abs(ratio / (old / fw) - 1.0))
        if res == "Z" and cell in KA3:
            ka["KA3"] = max(ka["KA3"], abs(-d_mean - KA3[cell]))
            # Added after KA3 failed as written (5.1 MeV): the recorded numbers are the MIXTURE's mean (signal
            # plus background) minus the data's, which is the signal-level difference times S / n.  KA3 stays
            # failed; this is the like-for-like comparison, reported beside it.
            ka["KA3b"] = max(ka.get("KA3b", 0.0), abs(-d_mean * S / n - KA3[cell]))
        out[res][cell] = {"n_win": n, "B": B, "sB": sB, "B_is_negative": bool(B < 0), "S_window": S, "N_m_full_range": N_m,
                          "window_share_fw": fw, "signal_mean": ms + MRES[res], "signal_var": vs, "model_mean": m_m,
                          "model_var": v_m, "ratio": ratio, "ratio_err": err, "sigma_ratio": float(np.sqrt(ratio)),
                          "ratio_kcompare3": old, "signal_minus_model_mean_MeV": d_mean}
        print("%-5s %9.0f %7.4f %9.5f %9.5f %9.4f %8.4f %8.4f %8.4f %+9.2f"
              % (res + cell, S, fw, vs, v_m, ratio, err, old, old / fw, d_mean))
out["known_answers"] = {"KA1_max_abs": ka["KA1"], "KA1_line": 1e-3, "KA1_pass": bool(ka["KA1"] < 1e-3),
                        "KA2_max_rel": ka["KA2"], "KA2_line": 1e-2, "KA2_pass": bool(ka["KA2"] < 1e-2),
                        "KA3_max_MeV": ka["KA3"], "KA3_line": 2.0, "KA3_pass": bool(ka["KA3"] < 2.0),
                        "KA3b_mixture_level_max_MeV_added_after_KA3_failed": ka["KA3b"]}
print(json.dumps(out["known_answers"]))
json.dump(out, open(os.path.join(HERE, "kbackend_bg_subtracted_v2.json"), "w", encoding="utf-8"), indent=1)
print("wrote kbackend_bg_subtracted_v2.json")
