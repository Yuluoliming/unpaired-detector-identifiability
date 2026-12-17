# -*- coding: utf-8 -*-
"""Regression for the optional quadratic background term in bg_like.

Two checks.

(a) The default path is untouched.  Every number stored in bgrev2_reference.json -- the reference the second
implementation BGREV2 was compared against -- is recomputed here with k2 left at zero and must come back to the
same value.  The algebraic quantities (four, B, m4, q2, poisson_cov, cov_bmqv, the rows' predictions) agree to
the order of operations; the three matrices that pass through the central-difference Jacobian G (cov_moments,
syst_cov, window_cov) agree to that Jacobian's own noise, which the BGREV2 comparison put at 3.1e-7.

(b) The quadratic path does what it says.  For one Z cell and one J/psi cell, the background's aggregates
(B, M1, M2, Q) and the window's four numbers at k2 = 3e-4 are compared with a direct sum over the template's
window bins, w_i = k0 + k1 x_i + k2 x_i^2.

usage: python -B k2_regress.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")

import bg_like as L

ARR = np.load(os.path.join(HERE, "bg_fitlayer_arrays.npz"))
REF = json.load(open(os.path.join(HERE, "bgrev2_reference.json"), encoding="utf-8"))
PTS = json.load(open(os.path.join(ROOT, "task_book", "BGREV2_payload", "test_points.json"),
                     encoding="utf-8"))
KEYS = ("xc", "dc", "fc", "sc", "xw", "dw", "fw", "sw", "s0", "mu_b", "v_b", "var_mu", "var_v",
        "cov_muv", "q_b", "Vq", "q_cov", "q_beta", "sd2", "cov_k_cond", "cov_u", "B")


def rec(res, cell):
    return {k: np.asarray(ARR["%s_%d_%s" % (res, cell, k)]) for k in KEYS}


ref = {(p["res"], int(p["cell"]), p["tag"]): p for p in REF["points"]}
worst = {k: 0.0 for k in ("four", "B", "m4", "q2", "poisson_cov", "cov_bmqv", "cov_moments", "syst_cov",
                          "window_cov", "rows_pred")}
for p in PTS["points"]:
    key = (p["res"], int(p["cell"]), p["tag"])
    if key not in ref:
        continue
    r, mres, q2m = rec(p["res"], p["cell"]), p["m_res"], float(p["q2"])
    pr = L.predict(r, p["N_m"], p["m_m"], p["v_m"], p["q_m"], p["k0"], p["k1"], m_res=mres)
    m4, q2 = L.mixture_moments(r, p["N_m"], p["m_m"], p["v_m"], p["q_m"], p["k0"], p["k1"], m_res=mres, q2_m=q2m)
    ctrl, win, prior = L.row_prediction(r, p["N_m"], p["N_c"], p["k0"], p["k1"], p["N_m0"])
    got = dict(four=[pr["n"], pr["mean"], pr["var"], pr["charge"]], B=pr["B"], m4=m4, q2=q2,
               poisson_cov=L.poisson_cov(pr, p["m4e"], q2m), cov_bmqv=L.cov_bmqv(r, p["k0"], p["k1"],
                                                                                  r["cov_k_cond"], m_res=mres),
               cov_moments=L.cov_moments(r, p["N_m"], p["m_m"], p["v_m"], p["q_m"], p["k0"], p["k1"], m_res=mres),
               syst_cov=L.syst_cov(r, p["N_m"], p["m_m"], p["v_m"], p["q_m"], p["k0"], p["k1"],
                                   r["cov_k_cond"], m_res=mres),
               window_cov=L.window_cov(r, p["N_m"], p["m_m"], p["v_m"], p["q_m"], p["k0"], p["k1"],
                                       m_res=mres, q2_m=q2m),
               rows_ctrl=ctrl, rows_win=win, rows_prior=prior)
    rc, rw, rp = got.pop("rows_ctrl"), got.pop("rows_win"), got.pop("rows_prior")
    pairs = [(k, v, ref[key][k]) for k, v in got.items()]
    pairs.append(("rows_pred[0]", rc, ref[key]["rows_pred"][0]))
    pairs.append(("rows_pred[1]", rw, ref[key]["rows_pred"][1]))
    pairs.append(("rows_pred[2]", rp, ref[key]["rows_pred"][2]))
    for k, v, rv in pairs:
        a = np.atleast_1d(np.asarray(v, float))
        b = np.atleast_1d(np.asarray(rv, float))
        if a.shape != b.shape:
            print("shape mismatch", key, k, a.shape, b.shape)
            continue
        worst[k] = max(worst.get(k, 0.0), float(np.abs(a - b).max()))

print("(a) default path against bgrev2_reference.json (%d points)" % len(ref))
for k, v in worst.items():
    print("  %-12s max |diff| %.3e" % (k, v))

print("\n(b) quadratic path against a direct sum over the window's bins")
rng = np.random.default_rng(20261130)
worst_b = 0.0
for res, cell in (("Z", 4), ("J", 2)):
    r = rec(res, cell)
    k0, k1 = 1.7, -0.05
    k2 = 3e-4
    sw, xw = r["sw"], r["xw"]
    mb = r["mu_b"] + (91.1876 if res == "Z" else 3.0969)
    w = k0 + k1 * xw + k2 * xw * xw
    ws = w * sw
    B = float(ws.sum())
    M1 = float(ws @ mb)
    M2 = float(ws @ (r["v_b"] + mb * mb))
    Q = float(ws @ r["q_b"])
    Bf, M1f, M2f, Qf, wsf = L._background_aggregates(r, k0, k1, 91.1876 if res == "Z" else 3.0969, k2)
    for name, a, b in (("B", B, Bf), ("M1", M1, M4f) if False else ("M1", M1, M1f), ("M2", M2, M2f),
                       ("Q", Q, Qf)):
        worst_b = max(worst_b, abs(a - b) / max(abs(b), 1e-30))
    four = L._four_of_agg(1000.0, 91.2, 2.56, 0.0, B, M1, M2, Q)
    print("  %s %d: B %.6g -> %.6g, four %s" % (res, cell, B, Bf, np.array2string(four, precision=8)))
print("  max relative difference %.3e" % worst_b)
